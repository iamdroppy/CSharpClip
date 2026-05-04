using System;
using System.Collections.Generic;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace ClipSharp;

/// <summary>
/// Image preprocessing for CLIP. Handles loading, resizing, cropping, and normalization.
/// </summary>
public static class ImagePreprocessor
{
    // CLIP normalization constants (ImageNet statistics)
    private static readonly float[] Mean = { 0.48145466f, 0.4578275f, 0.40821073f };
    private static readonly float[] Std = { 0.26862954f, 0.26130258f, 0.27577711f };

    /// <summary>
    /// Load and preprocess a single image for CLIP.
    /// </summary>
    /// <param name="imagePath">Path to the image file</param>
    /// <param name="resolution">Target resolution (square image)</param>
    /// <returns>Preprocessed tensor [1, 3, H, W] with normalized values</returns>
    public static Tensor LoadAndPreprocess(string imagePath, int resolution)
    {
        // Load image
        using var image = Image.Load<Rgb24>(imagePath);

        // Resize: scale shorter edge to resolution, maintaining aspect ratio
        ResizeToResolution(image, resolution);

        // Center crop to resolution x resolution
        CenterCrop(image, resolution);

        // Convert to tensor and normalize
        var tensor = ImageToTensor(image, resolution);
        NormalizeTensor(tensor);

        return tensor;
    }

    /// <summary>
    /// Preprocess multiple images into a batch.
    /// </summary>
    /// <param name="imagePaths">Array of image file paths</param>
    /// <param name="resolution">Target resolution for each image</param>
    /// <returns>Batch tensor [N, 3, H, W] with normalized values</returns>
    public static Tensor PreprocessBatch(string[] imagePaths, int resolution)
    {
        var images = new List<Tensor>();

        foreach (var imagePath in imagePaths)
        {
            var tensor = LoadAndPreprocess(imagePath, resolution);
            images.Add(tensor);
        }

        // Stack tensors along batch dimension
        return StackTensors(images, resolution);
    }

    /// <summary>
    /// Resize image so shorter edge matches resolution, maintaining aspect ratio.
    /// </summary>
    private static void ResizeToResolution(Image<Rgb24> image, int resolution)
    {
        var width = image.Width;
        var height = image.Height;

        float scale;
        if (width < height)
        {
            scale = (float)resolution / width;
        }
        else
        {
            scale = (float)resolution / height;
        }

        var newWidth = (int)(width * scale);
        var newHeight = (int)(height * scale);

        image.Mutate(x => x.Resize(new ResizeOptions
        {
            Size = new Size(newWidth, newHeight),
            Mode = ResizeMode.Min
        }));
    }

    /// <summary>
    /// Center crop image to a square.
    /// </summary>
    private static void CenterCrop(Image<Rgb24> image, int resolution)
    {
        var width = image.Width;
        var height = image.Height;

        var cropX = (width - resolution) / 2;
        var cropY = (height - resolution) / 2;

        image.Mutate(x => x.Crop(new Rectangle(cropX, cropY, resolution, resolution)));
    }

    /// <summary>
    /// Convert RGB24 image to float tensor [1, 3, H, W] with values in [0, 1].
    /// </summary>
    private static Tensor ImageToTensor(Image<Rgb24> image, int resolution)
    {
        int height = image.Height;
        int width = image.Width;

        // Create tensor [1, 3, H, W]
        var shape = new int[] { 1, 3, height, width };
        var data = new float[1 * 3 * height * width];

        // Copy pixel data: channels first layout
        for (int h = 0; h < height; h++)
        {
            for (int w = 0; w < width; w++)
            {
                var pixel = image[w, h];

                // Normalize to [0, 1]
                float r = pixel.R / 255.0f;
                float g = pixel.G / 255.0f;
                float b = pixel.B / 255.0f;

                // CHW layout: R channel, then G channel, then B channel
                data[0 * height * width + h * width + w] = r;  // R channel
                data[1 * height * width + h * width + w] = g;  // G channel
                data[2 * height * width + h * width + w] = b;  // B channel
            }
        }

        return new Tensor(data, shape);
    }

    /// <summary>
    /// Normalize tensor in-place using ImageNet statistics.
    /// </summary>
    private static void NormalizeTensor(Tensor tensor)
    {
        var data = tensor.Data;
        int height = tensor.Shape[2];
        int width = tensor.Shape[3];

        for (int c = 0; c < 3; c++)
        {
            for (int h = 0; h < height; h++)
            {
                for (int w = 0; w < width; w++)
                {
                    int idx = c * height * width + h * width + w;
                    data[idx] = (data[idx] - Mean[c]) / Std[c];
                }
            }
        }
    }

    /// <summary>
    /// Stack multiple single-image tensors into a batch.
    /// </summary>
    private static Tensor StackTensors(List<Tensor> tensors, int resolution)
    {
        if (tensors.Count == 0)
            throw new ArgumentException("Cannot stack empty tensor list");

        int batchSize = tensors.Count;
        var shape = new int[] { batchSize, 3, resolution, resolution };
        var data = new float[batchSize * 3 * resolution * resolution];

        int offset = 0;
        foreach (var tensor in tensors)
        {
            Array.Copy(tensor.Data, 0, data, offset, tensor.Data.Length);
            offset += tensor.Data.Length;
        }

        return new Tensor(data, shape);
    }
}
