using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ClipSharp;

/// <summary>
/// Loads model weights from SafeTensors format.
/// </summary>
public static class WeightLoader
{
    /// <summary>
    /// Load all tensors from a SafeTensors file.
    /// </summary>
    /// <param name="filePath">Path to the .safetensors file</param>
    /// <returns>Dictionary mapping tensor names to Tensor objects</returns>
    public static Dictionary<string, Tensor> LoadSafeTensors(string filePath)
    {
        var result = new Dictionary<string, Tensor>();

        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read);

        // Read header length (8 bytes, little-endian uint64)
        var headerLengthBytes = new byte[8];
        fs.Read(headerLengthBytes, 0, 8);
        ulong headerLength = BitConverter.ToUInt64(headerLengthBytes, 0);

        // Read header JSON
        var headerBytes = new byte[headerLength];
        fs.Read(headerBytes, 0, (int)headerLength);
        var headerJson = System.Text.Encoding.UTF8.GetString(headerBytes);

        // Parse JSON header
        var options = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var header = JsonSerializer.Deserialize<Dictionary<string, TensorMetadata>>(headerJson, options);

        if (header == null)
            throw new InvalidOperationException("Failed to parse SafeTensors header");

        // Process each tensor
        foreach (var kvp in header)
        {
            var tensorName = kvp.Key;
            var metadata = kvp.Value;

            // Skip metadata entries
            if (tensorName == "__metadata__")
                continue;

            // Seek to tensor data (offsets are relative to start of data section)
            long dataStart = 8 + (long)headerLength;
            fs.Seek(dataStart + (long)metadata.DataOffsets[0], SeekOrigin.Begin);

            // Read tensor data
            ulong dataSize = metadata.DataOffsets[1] - metadata.DataOffsets[0];
            var tensorData = new byte[dataSize];
            fs.Read(tensorData, 0, (int)dataSize);

            // Convert to float array based on dtype
            float[] floatData = ConvertToFloat(tensorData, metadata.Dtype);

            // Create tensor
            result[tensorName] = new Tensor(floatData, metadata.Shape);
        }

        return result;
    }

    /// <summary>
    /// Convert raw bytes to float array based on dtype.
    /// </summary>
    private static float[] ConvertToFloat(byte[] data, string dtype)
    {
        return dtype switch
        {
            "F32" => ConvertF32(data),
            "F16" => ConvertF16(data),
            "BF16" => ConvertBF16(data),
            _ => throw new NotSupportedException($"Unsupported dtype: {dtype}")
        };
    }

    /// <summary>
    /// Convert F32 (float32) bytes to float array.
    /// </summary>
    private static float[] ConvertF32(byte[] data)
    {
        var floats = new float[data.Length / 4];
        Buffer.BlockCopy(data, 0, floats, 0, data.Length);
        return floats;
    }

    /// <summary>
    /// Convert F16 (float16) bytes to float array.
    /// </summary>
    private static float[] ConvertF16(byte[] data)
    {
        if (data.Length % 2 != 0)
            throw new InvalidOperationException("Invalid F16 data length");

        var floats = new float[data.Length / 2];

        for (int i = 0; i < floats.Length; i++)
        {
            ushort half = BitConverter.ToUInt16(data, i * 2);
            floats[i] = HalfToFloat(half);
        }

        return floats;
    }

    /// <summary>
    /// Convert BF16 (bfloat16) bytes to float array.
    /// </summary>
    private static float[] ConvertBF16(byte[] data)
    {
        if (data.Length % 2 != 0)
            throw new InvalidOperationException("Invalid BF16 data length");

        var floats = new float[data.Length / 2];

        for (int i = 0; i < floats.Length; i++)
        {
            ushort bf16 = BitConverter.ToUInt16(data, i * 2);
            floats[i] = BFloat16ToFloat(bf16);
        }

        return floats;
    }

    /// <summary>
    /// Convert half-precision (float16) to single-precision (float32).
    /// </summary>
    private static float HalfToFloat(ushort half)
    {
        // Use .NET 6+ System.Half type
        return (float)BitConverter.UInt16BitsToHalf(half);
    }

    /// <summary>
    /// Convert bfloat16 to float32.
    /// BF16 is the upper 16 bits of float32, so shift left by 16.
    /// </summary>
    private static float BFloat16ToFloat(ushort bf16)
    {
        uint bits = ((uint)bf16) << 16;
        return BitConverter.UInt32BitsToSingle(bits);
    }
}

/// <summary>
/// Metadata for a tensor in SafeTensors format.
/// </summary>
internal class TensorMetadata
{
    [JsonPropertyName("dtype")]
    public string Dtype { get; set; } = "F32";

    [JsonPropertyName("shape")]
    public int[] Shape { get; set; } = Array.Empty<int>();

    [JsonPropertyName("data_offsets")]
    public ulong[] DataOffsets { get; set; } = Array.Empty<ulong>();
}
