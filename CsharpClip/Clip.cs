using System;
using System.Collections.Generic;

namespace ClipSharp;

/// <summary>
/// Main public API for CLIP model loading and inference.
/// </summary>
public static class Clip
{
    private static SimpleTokenizer? _tokenizer;
    private static string? _cachedBpePath;

    /// <summary>
    /// Get or create a tokenizer instance.
    /// </summary>
    /// <param name="bpePath">Optional path to BPE vocabulary file. If not provided, uses cached path.</param>
    /// <returns>A SimpleTokenizer instance</returns>
    public static SimpleTokenizer GetTokenizer(string? bpePath = null)
    {
        // Use provided path, cached path, or try default location
        var pathToUse = bpePath ?? _cachedBpePath ?? "bpe_simple_vocab_16e6.txt.gz";

        if (_tokenizer == null || (bpePath != null && bpePath != _cachedBpePath))
        {
            _tokenizer = new SimpleTokenizer(pathToUse);
            _cachedBpePath = pathToUse;
        }

        return _tokenizer;
    }

    /// <summary>
    /// Load a CLIP model from a SafeTensors file.
    /// </summary>
    /// <param name="modelPath">Path to the .safetensors model file</param>
    /// <param name="bpePath">Optional path to the BPE vocabulary file for tokenization</param>
    /// <returns>Tuple of (model, imageResolution)</returns>
    public static (ClipModel model, int imageResolution) Load(string modelPath, string? bpePath = null)
    {
        // Initialize tokenizer if needed
        if (bpePath != null)
        {
            GetTokenizer(bpePath);
        }

        // Load weights from SafeTensors
        var stateDict = WeightLoader.LoadSafeTensors(modelPath);

        // Build model from weights
        var model = ClipModel.BuildModel(stateDict);

        return (model, model.ImageResolution);
    }

    /// <summary>
    /// Tokenize text inputs to token ID arrays.
    /// </summary>
    /// <param name="texts">Array of text strings to tokenize</param>
    /// <param name="contextLength">Maximum sequence length (default 77)</param>
    /// <param name="truncate">Whether to truncate sequences longer than contextLength</param>
    /// <returns>Token ID array [batchSize, contextLength]</returns>
    public static int[,] Tokenize(string[] texts, int contextLength = 77, bool truncate = false)
    {
        var tokenizer = GetTokenizer();
        return tokenizer.Tokenize(texts, contextLength, truncate);
    }

    /// <summary>
    /// Preprocess a single image for CLIP inference.
    /// </summary>
    /// <param name="imagePath">Path to the image file</param>
    /// <param name="resolution">Target image resolution (default 224)</param>
    /// <returns>Preprocessed image tensor [1, 3, H, W]</returns>
    public static Tensor PreprocessImage(string imagePath, int resolution = 224)
    {
        return ImagePreprocessor.LoadAndPreprocess(imagePath, resolution);
    }

    /// <summary>
    /// Preprocess multiple images for CLIP inference.
    /// </summary>
    /// <param name="imagePaths">Array of image file paths</param>
    /// <param name="resolution">Target image resolution (default 224)</param>
    /// <returns>Preprocessed image batch tensor [N, 3, H, W]</returns>
    public static Tensor PreprocessImages(string[] imagePaths, int resolution = 224)
    {
        return ImagePreprocessor.PreprocessBatch(imagePaths, resolution);
    }
}
