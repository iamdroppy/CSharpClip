namespace ClipSharp;

using System;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// Residual attention block: attention + MLP with residual connections
/// </summary>
public class ResidualAttentionBlock : Module
{
    private MultiHeadAttention _attn;
    private LayerNorm _ln1;
    private LayerNorm _ln2;
    private Linear _mlpCFc;
    private Linear _mlpCProj;
    private QuickGELU _gelu;
    private Tensor _attnMask;
    private int _dModel;

    public ResidualAttentionBlock(int dModel, int nHead, Tensor attnMask = null)
    {
        _dModel = dModel;
        _attnMask = attnMask;

        _attn = new MultiHeadAttention(dModel, nHead);
        RegisterModule("attn", _attn);

        _ln1 = new LayerNorm(dModel);
        RegisterModule("ln_1", _ln1);

        _ln2 = new LayerNorm(dModel);
        RegisterModule("ln_2", _ln2);

        _mlpCFc = new Linear(dModel, dModel * 4);
        RegisterModule("mlp.c_fc", _mlpCFc);

        _mlpCProj = new Linear(dModel * 4, dModel);
        RegisterModule("mlp.c_proj", _mlpCProj);

        _gelu = new QuickGELU();
    }

    public Tensor Forward(Tensor x)
    {
        // Self-attention with residual
        var ln1Out = _ln1.Forward(x);
        var attnOut = _attn.Forward(ln1Out, ln1Out, ln1Out, _attnMask);
        x = x + attnOut;

        // MLP with residual
        var ln2Out = _ln2.Forward(x);
        var mlpOut = _mlpCFc.Forward(ln2Out);
        mlpOut = _gelu.Forward(mlpOut);
        mlpOut = _mlpCProj.Forward(mlpOut);
        x = x + mlpOut;

        return x;
    }
}

/// <summary>
/// Transformer: stack of residual attention blocks
/// </summary>
public class Transformer : Module
{
    private List<ResidualAttentionBlock> _resblocks;
    private int _width;
    private int _layers;

    public Transformer(int width, int layers, int heads, Tensor attnMask = null)
    {
        _width = width;
        _layers = layers;
        _resblocks = new List<ResidualAttentionBlock>();

        for (int i = 0; i < layers; i++)
        {
            var block = new ResidualAttentionBlock(width, heads, attnMask);
            _resblocks.Add(block);
            RegisterModule($"resblocks.{i}", block);
        }
    }

    public Tensor Forward(Tensor x)
    {
        foreach (var block in _resblocks)
            x = block.Forward(x);
        return x;
    }
}

/// <summary>
/// Bottleneck residual block for ResNet
/// </summary>
public class Bottleneck : Module
{
    private Conv2d _conv1;
    private BatchNorm2d _bn1;
    private Conv2d _conv2;
    private BatchNorm2d _bn2;
    private Conv2d _conv3;
    private BatchNorm2d _bn3;
    // Downsample components (not a Sequential, to match Python's key naming)
    private AvgPool2d _dsPool;
    private Conv2d _dsConv;
    private BatchNorm2d _dsBn;
    private bool _hasDownsample;
    private AvgPool2d _avgpool;
    private ReLU _relu;
    private int _expansion;
    private int _stride;

    public Bottleneck(int inplanes, int planes, int stride = 1)
    {
        _expansion = 4;
        _stride = stride;
        _relu = new ReLU();

        // All conv layers have stride 1. An avgpool is performed after conv2 when stride > 1.
        _conv1 = new Conv2d(inplanes, planes, 1, bias: false);
        RegisterModule("conv1", _conv1);

        _bn1 = new BatchNorm2d(planes);
        RegisterModule("bn1", _bn1);

        _conv2 = new Conv2d(planes, planes, 3, stride: 1, padding: 1, bias: false);
        RegisterModule("conv2", _conv2);

        _bn2 = new BatchNorm2d(planes);
        RegisterModule("bn2", _bn2);

        _avgpool = stride > 1 ? new AvgPool2d(stride) : null;

        _conv3 = new Conv2d(planes, planes * _expansion, 1, bias: false);
        RegisterModule("conv3", _conv3);

        _bn3 = new BatchNorm2d(planes * _expansion);
        RegisterModule("bn3", _bn3);

        // Downsample path: Python uses OrderedDict with keys "-1", "0", "1"
        // "-1" = AvgPool (no params), "0" = Conv2d, "1" = BatchNorm2d
        _hasDownsample = stride > 1 || inplanes != planes * _expansion;
        if (_hasDownsample)
        {
            if (stride > 1)
                _dsPool = new AvgPool2d(stride);
            _dsConv = new Conv2d(inplanes, planes * _expansion, 1, stride: 1, bias: false);
            RegisterModule("downsample.0", _dsConv);
            _dsBn = new BatchNorm2d(planes * _expansion);
            RegisterModule("downsample.1", _dsBn);
        }
    }

    public Tensor Forward(Tensor x)
    {
        var identity = x;

        var out_ = _relu.Forward(_bn1.Forward(_conv1.Forward(x)));
        out_ = _relu.Forward(_bn2.Forward(_conv2.Forward(out_)));

        if (_avgpool != null)
            out_ = _avgpool.Forward(out_);

        out_ = _bn3.Forward(_conv3.Forward(out_));

        if (_hasDownsample)
        {
            if (_dsPool != null)
                identity = _dsPool.Forward(identity);
            identity = _dsBn.Forward(_dsConv.Forward(identity));
        }

        out_ = out_ + identity;
        out_ = _relu.Forward(out_);

        return out_;
    }
}

/// <summary>
/// Attention-based pooling for spatial dimensions
/// </summary>
public class AttentionPool2d : Module
{
    private Tensor _positionalEmbedding;
    private Linear _qProj;
    private Linear _kProj;
    private Linear _vProj;
    private Linear _cProj;
    private int _spacialDim;
    private int _embedDim;
    private int _numHeads;
    private int _outputDim;
    private int _headDim;

    public AttentionPool2d(int spacialDim, int embedDim, int numHeads, int outputDim = -1)
    {
        _spacialDim = spacialDim;
        _embedDim = embedDim;
        _numHeads = numHeads;
        _outputDim = outputDim == -1 ? embedDim : outputDim;
        _headDim = embedDim / numHeads;

        _positionalEmbedding = Tensor.Empty(new[] { spacialDim * spacialDim + 1, embedDim });
        RegisterParameter("positional_embedding", _positionalEmbedding);

        _qProj = new Linear(embedDim, embedDim);
        RegisterModule("q_proj", _qProj);

        _kProj = new Linear(embedDim, embedDim);
        RegisterModule("k_proj", _kProj);

        _vProj = new Linear(embedDim, embedDim);
        RegisterModule("v_proj", _vProj);

        _cProj = new Linear(embedDim, _outputDim);
        RegisterModule("c_proj", _cProj);
    }

    public Tensor Forward(Tensor x)
    {
        // x is [batch, channels, H, W]
        int batch = x.Shape[0];
        int channels = x.Shape[1];
        int h = x.Shape[2];
        int w = x.Shape[3];

        // Flatten spatial dimensions: [batch, channels, H*W]
        x = x.Reshape(new[] { batch, channels, h * w });

        // Permute to [H*W, batch, channels]
        x = x.Permute(new[] { 2, 0, 1 });

        // Compute mean across spatial dimension
        var mean = x.Mean(0, keepdim: true); // [1, batch, channels]

        // Prepend class token (mean of spatial features)
        x = Tensor.Cat(new[] { mean, x }, dim: 0); // [H*W+1, batch, channels]

        // Add positional embeddings
        x = x + _positionalEmbedding.Unsqueeze(1); // broadcast over batch

        // Multi-head attention with separate Q,K,V projections
        // Q is the first token (class token)
        var q = x.SliceRow(0, 0).Unsqueeze(0); // [1, batch, embedDim]
        var k = x; // [H*W+1, batch, embedDim]
        var v = x; // [H*W+1, batch, embedDim]

        // Project
        q = _qProj.Forward(q); // [1, batch, embedDim]
        k = _kProj.Forward(k); // [H*W+1, batch, embedDim]
        v = _vProj.Forward(v); // [H*W+1, batch, embedDim]

        // Reshape for multi-head attention
        // q: [1, batch, embedDim] -> [1, batch*numHeads, headDim]
        // k, v: [H*W+1, batch, embedDim] -> [H*W+1, batch*numHeads, headDim]
        int seqLenK = k.Shape[0];

        q = q.Reshape(new[] { 1, batch * _numHeads, _headDim });
        k = k.Reshape(new[] { seqLenK, batch * _numHeads, _headDim });
        v = v.Reshape(new[] { seqLenK, batch * _numHeads, _headDim });

        // Transpose to [batch*numHeads, seqLen, headDim]
        q = q.Permute(new[] { 1, 0, 2 });
        k = k.Permute(new[] { 1, 0, 2 });
        v = v.Permute(new[] { 1, 0, 2 });

        // Attention scores
        var scores = q.MatMul(k.Transpose(1, 2)) / (float)Math.Sqrt(_headDim);
        scores = scores.Softmax(2);

        // Apply attention
        var attnOut = scores.MatMul(v); // [batch*numHeads, 1, headDim]

        // Reshape back: [batch*numHeads, 1, headDim] -> [1, batch*numHeads, headDim]
        attnOut = attnOut.Permute(new[] { 1, 0, 2 });
        // -> [1, batch, embedDim]
        attnOut = attnOut.Reshape(new[] { 1, batch, _embedDim });

        // Project output
        var output = _cProj.Forward(attnOut); // [1, batch, outputDim]

        // Return [batch, outputDim]
        return output.Squeeze(0);
    }
}

/// <summary>
/// Modified ResNet for vision (CLIP's vision tower)
/// </summary>
public class ModifiedResNet : Module
{
    private Conv2d _conv1;
    private BatchNorm2d _bn1;
    private Conv2d _conv2;
    private BatchNorm2d _bn2;
    private Conv2d _conv3;
    private BatchNorm2d _bn3;
    private AvgPool2d _avgpool;
    private Sequential _layer1;
    private Sequential _layer2;
    private Sequential _layer3;
    private Sequential _layer4;
    private AttentionPool2d _attnpool;
    private int[] _layers;
    private int _outputDim;
    private int _heads;
    private int _width;
    private int _inplanes; // mutable during construction

    public ModifiedResNet(int[] layers, int outputDim, int heads, int inputResolution = 224, int width = 64)
    {
        _layers = layers;
        _outputDim = outputDim;
        _heads = heads;
        _width = width;

        // Initial stem: 3 conv layers
        _conv1 = new Conv2d(3, width / 2, 3, stride: 2, padding: 1, bias: false);
        RegisterModule("conv1", _conv1);

        _bn1 = new BatchNorm2d(width / 2);
        RegisterModule("bn1", _bn1);

        _conv2 = new Conv2d(width / 2, width / 2, 3, padding: 1, bias: false);
        RegisterModule("conv2", _conv2);

        _bn2 = new BatchNorm2d(width / 2);
        RegisterModule("bn2", _bn2);

        _conv3 = new Conv2d(width / 2, width, 3, padding: 1, bias: false);
        RegisterModule("conv3", _conv3);

        _bn3 = new BatchNorm2d(width);
        RegisterModule("bn3", _bn3);

        _avgpool = new AvgPool2d(2);

        // Residual layers (tracks _inplanes internally like Python)
        _inplanes = width;
        _layer1 = MakeLayer(width, layers[0], 1);
        RegisterModule("layer1", _layer1);

        _layer2 = MakeLayer(width * 2, layers[1], 2);
        RegisterModule("layer2", _layer2);

        _layer3 = MakeLayer(width * 4, layers[2], 2);
        RegisterModule("layer3", _layer3);

        _layer4 = MakeLayer(width * 8, layers[3], 2);
        RegisterModule("layer4", _layer4);

        // Attention pooling: embed_dim = width * 32
        int embedDim = width * 32;
        int gridSize = inputResolution / 32;
        _attnpool = new AttentionPool2d(gridSize, embedDim, heads, outputDim);
        RegisterModule("attnpool", _attnpool);
    }

    private Sequential MakeLayer(int planes, int blocks, int stride)
    {
        var seq = new Sequential();
        seq.Add(new Bottleneck(_inplanes, planes, stride));

        _inplanes = planes * 4; // expansion = 4
        for (int i = 1; i < blocks; i++)
            seq.Add(new Bottleneck(_inplanes, planes));

        return seq;
    }

    public Tensor Forward(Tensor x)
    {
        // Stem
        x = _conv1.Forward(x);
        x = _bn1.Forward(x);
        x = new ReLU().Forward(x);
        x = _conv2.Forward(x);
        x = _bn2.Forward(x);
        x = new ReLU().Forward(x);
        x = _conv3.Forward(x);
        x = _bn3.Forward(x);
        x = new ReLU().Forward(x);
        x = _avgpool.Forward(x);

        // Residual layers
        foreach (var block in _layer1.Layers)
            x = ((Bottleneck)block).Forward(x);

        foreach (var block in _layer2.Layers)
            x = ((Bottleneck)block).Forward(x);

        foreach (var block in _layer3.Layers)
            x = ((Bottleneck)block).Forward(x);

        foreach (var block in _layer4.Layers)
            x = ((Bottleneck)block).Forward(x);

        // Attention pooling
        x = _attnpool.Forward(x);

        return x;
    }
}

/// <summary>
/// Vision Transformer (ViT) for image encoding
/// </summary>
public class VisionTransformer : Module
{
    private Conv2d _conv1;
    private Tensor _classEmbedding;
    private Tensor _positionalEmbedding;
    private Tensor _proj;
    private LayerNorm _lnPre;
    private Transformer _transformer;
    private LayerNorm _lnPost;
    private int _inputResolution;
    private int _patchSize;
    private int _width;
    private int _gridSize;
    private int _outputDim;

    public VisionTransformer(int inputResolution, int patchSize, int width, int layers, int heads, int outputDim)
    {
        _inputResolution = inputResolution;
        _patchSize = patchSize;
        _width = width;
        _outputDim = outputDim;
        _gridSize = inputResolution / patchSize;

        _conv1 = new Conv2d(3, width, patchSize, stride: patchSize, bias: false);
        RegisterModule("conv1", _conv1);

        _classEmbedding = Tensor.Empty(new[] { width });
        RegisterParameter("class_embedding", _classEmbedding);

        _positionalEmbedding = Tensor.Empty(new[] { _gridSize * _gridSize + 1, width });
        RegisterParameter("positional_embedding", _positionalEmbedding);

        _lnPre = new LayerNorm(width);
        RegisterModule("ln_pre", _lnPre);

        _transformer = new Transformer(width, layers, heads);
        RegisterModule("transformer", _transformer);

        _lnPost = new LayerNorm(width);
        RegisterModule("ln_post", _lnPost);

        _proj = Tensor.Empty(new[] { width, outputDim });
        RegisterParameter("proj", _proj);
    }

    public Tensor Forward(Tensor x)
    {
        // Input: [batch, 3, H, W]
        int batch = x.Shape[0];

        // Patch embedding
        x = _conv1.Forward(x); // [batch, width, grid, grid]

        // Flatten patches: [batch, width, grid*grid]
        int gridSize = x.Shape[2];
        x = x.Reshape(new[] { batch, _width, gridSize * gridSize });

        // Permute to [batch, grid*grid, width]
        x = x.Permute(new[] { 0, 2, 1 });

        // Prepend class token
        var classToken = _classEmbedding.Unsqueeze(0).Unsqueeze(0); // [1, 1, width]
        classToken = classToken.Expand(new[] { batch, 1, _width }); // [batch, 1, width]
        x = Tensor.Cat(new[] { classToken, x }, dim: 1); // [batch, grid*grid+1, width]

        // Add positional embeddings
        x = x + _positionalEmbedding.Unsqueeze(0); // broadcast over batch

        // Permute to transformer format: [seqLen, batch, width]
        x = x.Permute(new[] { 1, 0, 2 });

        // Pre-norm
        x = _lnPre.Forward(x);

        // Transformer
        x = _transformer.Forward(x);

        // Permute back: [batch, seqLen, width]
        x = x.Permute(new[] { 1, 0, 2 });

        // Extract CLS token
        x = x.SliceRow(1, 0); // [batch, width]

        // Post-norm
        x = _lnPost.Forward(x);

        // Project to output dimension
        x = x.MatMul(_proj); // [batch, outputDim]

        return x;
    }
}

/// <summary>
/// CLIP model: joint vision and text encoder with contrastive learning
/// </summary>
public class ClipModel : Module
{
    private Tensor _logitScale;
    private Tensor _positionalEmbedding;
    private Tensor _textProjection;
    private Module _visual;
    private Transformer _transformer;
    private Embedding _tokenEmbedding;
    private LayerNorm _lnFinal;
    private Tensor _attnMask;
    private int _embedDim;
    private int _contextLength;
    private int _vocabSize;
    private int _transformerWidth;
    public int ImageResolution { get; private set; }

    public ClipModel(
        int embedDim,
        int imageResolution,
        int[] visionLayers,
        int visionWidth,
        int visionPatchSize,
        int contextLength,
        int vocabSize,
        int transformerWidth,
        int transformerHeads,
        int transformerLayers)
    {
        _embedDim = embedDim;
        _contextLength = contextLength;
        _vocabSize = vocabSize;
        _transformerWidth = transformerWidth;
        ImageResolution = imageResolution;

        // Visual encoder
        if (visionLayers.Length == 4)
        {
            // ResNet: vision_heads = vision_width * 32 // 64
            int visionHeads = visionWidth * 32 / 64;
            _visual = new ModifiedResNet(visionLayers, embedDim, visionHeads, imageResolution, visionWidth);
        }
        else
        {
            // ViT: vision_heads = vision_width // 64
            int visionHeads = visionWidth / 64;
            _visual = new VisionTransformer(imageResolution, visionPatchSize, visionWidth, visionLayers[0], visionHeads, embedDim);
        }
        RegisterModule("visual", _visual);

        // Text encoder
        _tokenEmbedding = new Embedding(vocabSize, transformerWidth);
        RegisterModule("token_embedding", _tokenEmbedding);

        _positionalEmbedding = Tensor.Empty(new[] { contextLength, transformerWidth });
        RegisterParameter("positional_embedding", _positionalEmbedding);

        _transformer = new Transformer(transformerWidth, transformerLayers, transformerHeads, BuildAttentionMask());
        RegisterModule("transformer", _transformer);

        _lnFinal = new LayerNorm(transformerWidth);
        RegisterModule("ln_final", _lnFinal);

        _textProjection = Tensor.Empty(new[] { transformerWidth, embedDim });
        RegisterParameter("text_projection", _textProjection);

        _logitScale = Tensor.Full(1f, new[] { 1 });
        RegisterParameter("logit_scale", _logitScale);
    }

    private Tensor BuildAttentionMask()
    {
        var mask = Tensor.Full(float.NegativeInfinity, new[] { _contextLength, _contextLength });
        // Zero out lower triangle (positions that can attend to each other)
        for (int i = 0; i < _contextLength; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                mask[new[] { i, j }] = 0;
            }
        }
        return mask;
    }

    public Tensor EncodeImage(Tensor image)
    {
        if (_visual is VisionTransformer vit)
            return vit.Forward(image);
        else if (_visual is ModifiedResNet resnet)
            return resnet.Forward(image);
        throw new NotImplementedException();
    }

    public Tensor EncodeText(int[,] text)
    {
        // text shape: [batch, contextLength]
        int batch = text.GetLength(0);

        // Token embedding
        var x = _tokenEmbedding.Forward(text); // [batch, contextLength, width]

        // Add positional embedding
        x = x + _positionalEmbedding.Unsqueeze(0); // broadcast

        // Permute to [contextLength, batch, width]
        x = x.Permute(new[] { 1, 0, 2 });

        // Transformer
        x = _transformer.Forward(x);

        // Permute back: [batch, contextLength, width]
        x = x.Permute(new[] { 1, 0, 2 });

        // Apply ln_final
        x = _lnFinal.Forward(x);

        // Extract EOT token features (last non-zero token per batch)
        var eotFeatures = Tensor.Empty(new[] { batch, _transformerWidth });
        for (int b = 0; b < batch; b++)
        {
            int eotIdx = 0;
            // Find the position of EOT (highest index)
            for (int t = _contextLength - 1; t >= 0; t--)
            {
                if (text[b, t] != 0)
                {
                    eotIdx = t;
                    break;
                }
            }
            // Copy row eotIdx from x[b]
            for (int d = 0; d < _transformerWidth; d++)
                eotFeatures[new[] { b, d }] = x[new[] { b, eotIdx, d }];
        }

        // Project
        var projected = eotFeatures.MatMul(_textProjection); // [batch, embedDim]

        return projected;
    }

    public Tensor Forward(Tensor image, int[,] text)
    {
        var imageFeatures = EncodeImage(image); // [batch, embedDim]
        var textFeatures = EncodeText(text);     // [batch, embedDim]

        // L2 normalize
        var imageFeaturesNorm = imageFeatures / (imageFeatures.Norm(1, keepdim: true) + 1e-6f);
        var textFeaturesNorm = textFeatures / (textFeatures.Norm(1, keepdim: true) + 1e-6f);

        // Cosine similarity with learned temperature
        var logitScale = _logitScale.Exp();
        var logits = imageFeaturesNorm.MatMul(textFeaturesNorm.T()) * logitScale;

        return logits;
    }

    public static ClipModel BuildModel(Dictionary<string, Tensor> stateDict)
    {
        // Detect ViT vs ResNet (Python: vit = "visual.proj" in state_dict)
        bool isVit = stateDict.ContainsKey("visual.proj");

        // Extract text config from state dict shapes
        int embedDim = stateDict["text_projection"].Shape[1];
        int contextLength = stateDict["positional_embedding"].Shape[0];
        int vocabSize = stateDict["token_embedding.weight"].Shape[0];
        int transformerWidth = stateDict["ln_final.weight"].Shape[0];
        int transformerHeads = transformerWidth / 64;

        // Count text transformer layers
        int transformerLayers = stateDict.Keys
            .Where(k => k.StartsWith("transformer.resblocks."))
            .Select(k => int.TryParse(k.Split('.')[2], out int idx) ? idx : -1)
            .DefaultIfEmpty(-1).Max() + 1;

        int imageResolution;
        int visionWidth;
        int visionPatchSize;
        int[] visionLayers;

        if (isVit)
        {
            // ViT config
            var convWeight = stateDict["visual.conv1.weight"];
            visionWidth = convWeight.Shape[0];
            visionPatchSize = convWeight.Shape[2]; // conv kernel = patch_size

            // Count vision transformer layers
            int vitLayers = stateDict.Keys
                .Where(k => k.StartsWith("visual.transformer.resblocks.") && k.EndsWith(".attn.in_proj_weight"))
                .Count();
            visionLayers = new[] { vitLayers };

            // Infer image resolution from positional embedding
            var posEmbed = stateDict["visual.positional_embedding"];
            int gridSize = (int)Math.Round(Math.Sqrt(posEmbed.Shape[0] - 1));
            imageResolution = gridSize * visionPatchSize;
        }
        else
        {
            // ResNet config
            // Count blocks per layer: visual.layer{b}.{idx}.conv1.weight
            visionLayers = new int[4];
            for (int b = 1; b <= 4; b++)
            {
                string prefix = $"visual.layer{b}.";
                var blockIndices = stateDict.Keys
                    .Where(k => k.StartsWith(prefix))
                    .Select(k => k.Substring(prefix.Length).Split('.')[0])
                    .Distinct()
                    .Count();
                visionLayers[b - 1] = blockIndices;
            }

            visionWidth = stateDict["visual.layer1.0.conv1.weight"].Shape[0];
            visionPatchSize = 0; // Not used for ResNet

            // Infer resolution from attnpool positional embedding
            var attnPoolPosEmbed = stateDict["visual.attnpool.positional_embedding"];
            int outputWidth = (int)Math.Round(Math.Sqrt(attnPoolPosEmbed.Shape[0] - 1));
            imageResolution = outputWidth * 32;
        }

        // Remove non-parameter keys if present
        foreach (var key in new[] { "input_resolution", "context_length", "vocab_size" })
            stateDict.Remove(key);

        var model = new ClipModel(
            embedDim,
            imageResolution,
            visionLayers,
            visionWidth,
            visionPatchSize,
            contextLength,
            vocabSize,
            transformerWidth,
            transformerHeads,
            transformerLayers);

        model.LoadStateDict(stateDict);
        return model;
    }
}
