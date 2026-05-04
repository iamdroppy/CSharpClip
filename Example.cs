namespace ClipSharp;

using System;
using System.Linq;

/// <summary>
/// Usage example — mirrors the Python snippet:
///
///   model, preprocess = clip.load("ViT-B/32")
///   image = preprocess(Image.open("CLIP.png")).unsqueeze(0)
///   text  = clip.tokenize(["a diagram", "a dog", "a cat"])
///   logits_per_image, _ = model(image, text)
///   probs = logits_per_image.softmax(dim=-1)
///   print("Label probs:", probs)
/// </summary>
public static class Example
{
    public static void Run(string modelPath, string bpePath, string imagePath)
    {
        // ── Load ────────────────────────────────────────────────
        // Python:  model, preprocess = clip.load("ViT-B/32", device=device)
        var (model, imageResolution) = Clip.Load(modelPath, bpePath);

        // ── Image ──────────────────────────────────────────────
        // Python:  image = preprocess(Image.open("CLIP.png")).unsqueeze(0).to(device)
        var image = Clip.PreprocessImage(imagePath, imageResolution);

        // ── Text ───────────────────────────────────────────────
        // Python:  text = clip.tokenize(["a diagram", "a dog", "a cat"]).to(device)
        var text = Clip.Tokenize(
            new[] { "a diagram", "a dog", "a cat" });

        // ── Inference (no grad — we never have autograd) ───────
        // Python:  image_features = model.encode_image(image)
        var imageFeatures = model.EncodeImage(image);

        // Python:  text_features = model.encode_text(text)
        var textFeatures = model.EncodeText(text);

        // Python:  logits_per_image, logits_per_text = model(image, text)
        var logitsPerImage = model.Forward(image, text);

        // Python:  probs = logits_per_image.softmax(dim=-1).cpu().numpy()
        var probs = logitsPerImage.Softmax(logitsPerImage.Ndim - 1);

        // ── Print ──────────────────────────────────────────────
        // Python:  print("Label probs:", probs)
        Console.Write("Label probs: [");
        for (int i = 0; i < probs.Shape[1]; i++)
        {
            if (i > 0) Console.Write(", ");
            Console.Write($"{probs[0, i]:F7}");
        }
        Console.WriteLine("]");
        // Expected: [0.9927937, 0.0042107, 0.0029957]
    }
}
