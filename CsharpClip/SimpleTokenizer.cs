using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Net;

namespace ClipSharp;

/// <summary>
/// BPE tokenizer for CLIP. Ports the Python SimpleTokenizer implementation.
/// </summary>
public class SimpleTokenizer
{
    private readonly Dictionary<int, string> _byteEncoder;
    private readonly Dictionary<string, int> _byteDecoder;
    public readonly Dictionary<string, int> _encoder;
    private readonly Dictionary<int, string> _decoder;
    private readonly Dictionary<(string, string), int> _bpeRanks;
    private readonly Dictionary<string, string> _cache;
    private readonly Regex _tokenPattern;

    public SimpleTokenizer(string bpePath)
    {
        _byteEncoder = BytesToUnicode();
        _byteDecoder = _byteEncoder.ToDictionary(x => x.Value, x => x.Key);

        // Load BPE merges from gzip file
        var merges = LoadMerges(bpePath);

        // Build vocabulary
        var vocab = new List<string>(_byteEncoder.Values);
        vocab.AddRange(_byteEncoder.Values.Select(v => v + "</w>"));

        foreach (var (first, second) in merges)
        {
            vocab.Add(first + second);
        }

        vocab.Add("<|startoftext|>");
        vocab.Add("<|endoftext|>");

        // Create encoder/decoder mappings
        _encoder = new Dictionary<string, int>();
        for (int i = 0; i < vocab.Count; i++)
        {
            _encoder[vocab[i]] = i;
        }

        _decoder = _encoder.ToDictionary(x => x.Value, x => x.Key);

        // Create BPE ranks mapping
        _bpeRanks = new Dictionary<(string, string), int>();
        for (int i = 0; i < merges.Count; i++)
        {
            _bpeRanks[merges[i]] = i;
        }

        // Initialize cache with special tokens
        _cache = new Dictionary<string, string>
        {
            { "<|startoftext|>", "<|startoftext|>" },
            { "<|endoftext|>", "<|endoftext|>" }
        };

        // Compile tokenization regex pattern
        _tokenPattern = new Regex(
            @"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
            RegexOptions.IgnoreCase
        );
    }

    /// <summary>Map byte values (0-255) to unicode characters.</summary>
    private static Dictionary<int, string> BytesToUnicode()
    {
        var result = new Dictionary<int, string>();
        var bytes = new List<int>();

        // Printable ASCII + Latin-1 Supplement ranges
        for (int i = 33; i < 127; i++)
            bytes.Add(i);
        for (int i = 161; i < 173; i++)
            bytes.Add(i);
        for (int i = 174; i < 256; i++)
            bytes.Add(i);

        // Map remaining bytes to 256+n
        var n = 0;
        for (int i = 0; i < 256; i++)
        {
            if (!bytes.Contains(i))
            {
                bytes.Add(i);
                result[i] = char.ConvertFromUtf32(256 + n);
                n++;
            }
            else
            {
                result[i] = char.ConvertFromUtf32(i);
            }
        }

        return result;
    }

    /// <summary>Load BPE merges from gzip-compressed vocabulary file.</summary>
    private static List<(string, string)> LoadMerges(string bpePath)
    {
        using var fs = new FileStream(bpePath, FileMode.Open, FileAccess.Read);
        using var gz = new GZipStream(fs, CompressionMode.Decompress);
        using var sr = new StreamReader(gz, Encoding.UTF8);

        var lines = sr.ReadToEnd().Split('\n');

        // Skip first line (version), take up to index 48894
        var mergeLines = lines.Skip(1).Take(48895).ToList();

        var merges = new List<(string, string)>();
        foreach (var line in mergeLines)
        {
            if (string.IsNullOrWhiteSpace(line))
                continue;

            var parts = line.Split(' ');
            if (parts.Length == 2)
                merges.Add((parts[0], parts[1]));
        }

        return merges;
    }

    /// <summary>Apply basic text cleaning: unicode normalization and HTML unescape.</summary>
    private static string BasicClean(string text)
    {
        // Normalize to NFC form
        text = text.Normalize(NormalizationForm.FormC);

        // HTML decode twice (like Python ftfy does)
        text = WebUtility.HtmlDecode(text);
        text = WebUtility.HtmlDecode(text);

        return text;
    }

    /// <summary>Clean up whitespace: replace multiple spaces with single space, trim.</summary>
    private static string WhitespaceClean(string text)
    {
        text = Regex.Replace(text, @"\s+", " ");
        return text.Trim();
    }

    /// <summary>Apply BPE algorithm to a token string.</summary>
    private string Bpe(string token)
    {
        if (_cache.ContainsKey(token))
            return _cache[token];

        // Build word tuple: all chars individually, last char gets </w> suffix
        var chars = token.Select(c => c.ToString()).ToList();
        if (chars.Count > 0)
            chars[chars.Count - 1] = chars[chars.Count - 1] + "</w>";
        var word = chars;

        while (word.Count > 1)
        {
            // Find the pair with the lowest BPE rank
            var pairs = GetPairs(word);
            if (pairs.Count == 0)
                break;

            var bigram = pairs.OrderBy(p => _bpeRanks.ContainsKey(p) ? _bpeRanks[p] : int.MaxValue).First();

            if (!_bpeRanks.ContainsKey(bigram))
                break;

            // Merge the best pair
            var newWord = new List<string>();
            var i = 0;
            while (i < word.Count)
            {
                if (i == word.Count - 1)
                {
                    newWord.Add(word[i]);
                    i++;
                }
                else if (word[i] == bigram.Item1 && word[i + 1] == bigram.Item2)
                {
                    newWord.Add(bigram.Item1 + bigram.Item2);
                    i += 2;
                }
                else
                {
                    newWord.Add(word[i]);
                    i++;
                }
            }

            word = newWord;
        }

        var result = string.Join(" ", word);
        _cache[token] = result;
        return result;
    }

    /// <summary>Get all adjacent character pairs in a word.</summary>
    private static List<(string, string)> GetPairs(List<string> word)
    {
        var pairs = new List<(string, string)>();
        for (int i = 0; i < word.Count - 1; i++)
        {
            pairs.Add((word[i], word[i + 1]));
        }
        return pairs;
    }

    /// <summary>Encode text to token IDs.</summary>
    public List<int> Encode(string text)
    {
        text = WhitespaceClean(BasicClean(text)).ToLower();

        var tokens = new List<int>();
        var matches = _tokenPattern.Matches(text);

        foreach (Match match in matches)
        {
            var token = match.Value;

            // Convert to UTF-8 bytes, then map each byte through byte_encoder
            var utf8Bytes = Encoding.UTF8.GetBytes(token);
            var byteTokenStr = string.Concat(utf8Bytes.Select(b => _byteEncoder[(int)b]));

            // Apply BPE to the byte token
            var bpeTokens = Bpe(byteTokenStr).Split(' ');

            // Convert BPE tokens to IDs
            foreach (var bpeToken in bpeTokens)
            {
                if (_encoder.ContainsKey(bpeToken))
                {
                    tokens.Add(_encoder[bpeToken]);
                }
            }
        }

        return tokens;
    }

    /// <summary>Decode token IDs back to text.</summary>
    public string Decode(List<int> tokens)
    {
        var text = string.Concat(tokens.Select(t => _decoder.ContainsKey(t) ? _decoder[t] : ""));

        // Convert byte characters back to original characters
        var bytes = new List<byte>();
        foreach (char c in text)
        {
            var cs = c.ToString();
            if (_byteDecoder.ContainsKey(cs))
            {
                bytes.Add((byte)_byteDecoder[cs]);
            }
        }

        // Decode UTF-8 and replace </w> with space (word boundary marker)
        return Encoding.UTF8.GetString(bytes.ToArray()).Replace("</w>", " ");
    }

    /// <summary>Tokenize text inputs to a batch of token ID arrays.</summary>
    public int[,] Tokenize(string[] texts, int contextLength = 77, bool truncate = false)
    {
        var result = new int[texts.Length, contextLength];
        int sotToken = _encoder["<|startoftext|>"];
        int eotToken = _encoder["<|endoftext|>"];

        for (int i = 0; i < texts.Length; i++)
        {
            var tokens = Encode(texts[i]);

            // Start of text token
            var allTokens = new List<int> { sotToken };
            allTokens.AddRange(tokens);
            allTokens.Add(eotToken);

            // Truncate or error if too long
            if (allTokens.Count > contextLength)
            {
                if (truncate)
                {
                    allTokens = allTokens.Take(contextLength).ToList();
                    allTokens[contextLength - 1] = eotToken; // Ensure EOT at end
                }
                else
                {
                    throw new InvalidOperationException(
                        $"Input \"{texts[i]}\" is too long for context length {contextLength}");
                }
            }

            for (int j = 0; j < contextLength; j++)
            {
                result[i, j] = j < allTokens.Count ? allTokens[j] : 0;
            }
        }

        return result;
    }
}
