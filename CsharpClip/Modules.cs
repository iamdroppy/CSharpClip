namespace ClipSharp;

using System;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// Base class for all neural network modules.
/// Provides parameter and module registration, and state dict loading/saving.
/// </summary>
public abstract class Module
{
    protected Dictionary<string, Tensor> _parameters = new();
    protected Dictionary<string, Module> _modules = new();

    public void RegisterParameter(string name, Tensor param) => _parameters[name] = param;
    public void RegisterModule(string name, Module module) => _modules[name] = module;

    public virtual void LoadStateDict(Dictionary<string, Tensor> dict, string prefix = "")
    {
        foreach (var (name, param) in _parameters)
        {
            var key = prefix + name;
            if (dict.TryGetValue(key, out var value))
                param.CopyFrom(value);
        }
        foreach (var (name, module) in _modules)
            module.LoadStateDict(dict, prefix + name + ".");
    }

    public virtual Dictionary<string, Tensor> StateDict(string prefix = "")
    {
        var result = new Dictionary<string, Tensor>();
        foreach (var (name, param) in _parameters)
            result[prefix + name] = param;
        foreach (var (name, module) in _modules)
            foreach (var (k, v) in module.StateDict(prefix + name + "."))
                result[k] = v;
        return result;
    }
}

/// <summary>
/// Linear layer: output = input @ weight.T() + bias
/// </summary>
public class Linear : Module
{
    private Tensor _weight;
    private Tensor _bias;
    private bool _hasBias;
    private int _inFeatures;
    private int _outFeatures;

    public Linear(int inFeatures, int outFeatures, bool bias = true)
    {
        _inFeatures = inFeatures;
        _outFeatures = outFeatures;
        _hasBias = bias;

        _weight = Tensor.Empty(new[] { outFeatures, inFeatures });
        RegisterParameter("weight", _weight);

        if (_hasBias)
        {
            _bias = Tensor.Empty(new[] { outFeatures });
            RegisterParameter("bias", _bias);
        }
    }

    public Tensor Forward(Tensor input)
    {
        var originalShape = input.Shape;
        var batchSize = originalShape.Take(originalShape.Length - 1).Aggregate(1, (a, b) => a * b);
        var inFeatures = originalShape[originalShape.Length - 1];

        // Reshape to [N, inFeatures]
        var reshaped = input.Reshape(new[] { batchSize, inFeatures });

        // MatMul with transposed weight
        var output = reshaped.MatMul(_weight.T());

        // Add bias if present
        if (_hasBias)
            output = output + _bias;

        // Reshape back to original batch shape + outFeatures
        var outShape = originalShape.Take(originalShape.Length - 1).Append(_outFeatures).ToArray();
        output = output.Reshape(outShape);

        return output;
    }
}

/// <summary>
/// 2D Convolution layer
/// </summary>
public class Conv2d : Module
{
    private Tensor _weight;
    private Tensor _bias;
    private bool _hasBias;
    private int _inChannels;
    private int _outChannels;
    private int _kernelSize;
    private int _stride;
    private int _padding;

    public Conv2d(int inChannels, int outChannels, int kernelSize, int stride = 1, int padding = 0, bool bias = false)
    {
        _inChannels = inChannels;
        _outChannels = outChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = padding;
        _hasBias = bias;

        _weight = Tensor.Empty(new[] { outChannels, inChannels, kernelSize, kernelSize });
        RegisterParameter("weight", _weight);

        if (_hasBias)
        {
            _bias = Tensor.Empty(new[] { outChannels });
            RegisterParameter("bias", _bias);
        }
    }

    public Tensor Forward(Tensor input)
    {
        int batch = input.Shape[0];
        int inC = input.Shape[1];
        int inH = input.Shape[2];
        int inW = input.Shape[3];
        int outC = _weight.Shape[0];
        int kH = _weight.Shape[2];
        int kW = _weight.Shape[3];

        float[] resultData = Tensor.Backend.Conv2D(
            input.Data, batch, inC, inH, inW,
            _weight.Data, outC, kH, kW,
            _stride, _stride, _padding, _padding);

        int outH = (inH + 2 * _padding - kH) / _stride + 1;
        int outW = (inW + 2 * _padding - kW) / _stride + 1;
        var output = Tensor.FromArray(resultData, batch, outC, outH, outW);

        if (_hasBias)
        {
            // Broadcast bias [outC] over [batch, outC, outH, outW]
            var biasReshaped = _bias.Reshape(1, outC, 1, 1);
            output = output + biasReshaped;
        }

        return output;
    }
}

/// <summary>
/// Embedding layer: lookup embeddings by integer indices
/// </summary>
public class Embedding : Module
{
    private Tensor _weight;
    private int _numEmbeddings;
    private int _embeddingDim;

    public Embedding(int numEmbeddings, int embeddingDim)
    {
        _numEmbeddings = numEmbeddings;
        _embeddingDim = embeddingDim;

        _weight = Tensor.Empty(new[] { numEmbeddings, embeddingDim });
        RegisterParameter("weight", _weight);
    }

    public Tensor Forward(int[,] indices)
    {
        int batch = indices.GetLength(0);
        int seqLen = indices.GetLength(1);

        var output = Tensor.Empty(new[] { batch, seqLen, _embeddingDim });

        for (int b = 0; b < batch; b++)
        {
            var indicesFlat = new int[seqLen];
            for (int s = 0; s < seqLen; s++)
                indicesFlat[s] = indices[b, s];

            var embedded = _weight.EmbeddingLookup(indicesFlat);
            // embedded is [seqLen, embeddingDim], copy to output[b]
            for (int s = 0; s < seqLen; s++)
            {
                for (int d = 0; d < _embeddingDim; d++)
                {
                    output[new[] { b, s, d }] = embedded[new[] { s, d }];
                }
            }
        }

        return output;
    }
}

/// <summary>
/// Layer normalization: normalizes the last dimension
/// </summary>
public class LayerNorm : Module
{
    private Tensor _weight;
    private Tensor _bias;
    private int _normalizedShape;
    private float _eps;

    public LayerNorm(int normalizedShape, float eps = 1e-5f)
    {
        _normalizedShape = normalizedShape;
        _eps = eps;

        _weight = Tensor.Ones(new[] { normalizedShape });
        RegisterParameter("weight", _weight);

        _bias = Tensor.Zeros(new[] { normalizedShape });
        RegisterParameter("bias", _bias);
    }

    public Tensor Forward(Tensor input)
    {
        // Normalize over the last dimension
        var mean = input.Mean(input.Ndim - 1, keepdim: true);
        var variance = (input - mean) * (input - mean);
        variance = variance.Mean(input.Ndim - 1, keepdim: true);

        var normalized = (input - mean) / (variance.Sqrt() + _eps);
        return normalized * _weight + _bias;
    }
}

/// <summary>
/// Batch normalization 2D: normalizes per-channel using running statistics
/// </summary>
public class BatchNorm2d : Module
{
    private Tensor _weight;
    private Tensor _bias;
    private Tensor _runningMean;
    private Tensor _runningVar;
    private int _numFeatures;
    private float _eps;

    public BatchNorm2d(int numFeatures, float eps = 1e-5f, float momentum = 0.1f)
    {
        _numFeatures = numFeatures;
        _eps = eps;

        _weight = Tensor.Ones(new[] { numFeatures });
        RegisterParameter("weight", _weight);

        _bias = Tensor.Zeros(new[] { numFeatures });
        RegisterParameter("bias", _bias);

        _runningMean = Tensor.Zeros(new[] { numFeatures });
        _runningVar = Tensor.Ones(new[] { numFeatures });
    }

    public override void LoadStateDict(Dictionary<string, Tensor> dict, string prefix = "")
    {
        base.LoadStateDict(dict, prefix);

        var meanKey = prefix + "running_mean";
        if (dict.TryGetValue(meanKey, out var mean))
            _runningMean.CopyFrom(mean);

        var varKey = prefix + "running_var";
        if (dict.TryGetValue(varKey, out var var_))
            _runningVar.CopyFrom(var_);
    }

    public Tensor Forward(Tensor input)
    {
        // Input: [batch, channels, H, W]
        // Normalize per-channel using running_mean and running_var

        int batch = input.Shape[0];
        int channels = input.Shape[1];
        int h = input.Shape[2];
        int w = input.Shape[3];

        var output = Tensor.Empty(input.Shape);

        for (int c = 0; c < channels; c++)
        {
            float mean = _runningMean[new[] { c }];
            float var_ = _runningVar[new[] { c }];
            float scale = _weight[new[] { c }];
            float bias = _bias[new[] { c }];

            for (int b = 0; b < batch; b++)
            {
                for (int i = 0; i < h; i++)
                {
                    for (int j = 0; j < w; j++)
                    {
                        float x = input[new[] { b, c, i, j }];
                        float normalized = (x - mean) / (float)Math.Sqrt(var_ + _eps);
                        output[new[] { b, c, i, j }] = normalized * scale + bias;
                    }
                }
            }
        }

        return output;
    }
}

/// <summary>
/// Multi-head self-attention layer
/// </summary>
public class MultiHeadAttention : Module
{
    private Tensor _inProjWeight;
    private Tensor _inProjBias;
    private Tensor _outProjWeight;
    private Tensor _outProjBias;
    private int _embedDim;
    private int _numHeads;
    private int _headDim;

    public MultiHeadAttention(int embedDim, int numHeads)
    {
        _embedDim = embedDim;
        _numHeads = numHeads;
        _headDim = embedDim / numHeads;

        _inProjWeight = Tensor.Empty(new[] { 3 * embedDim, embedDim });
        RegisterParameter("in_proj_weight", _inProjWeight);

        _inProjBias = Tensor.Empty(new[] { 3 * embedDim });
        RegisterParameter("in_proj_bias", _inProjBias);

        _outProjWeight = Tensor.Empty(new[] { embedDim, embedDim });
        RegisterParameter("out_proj.weight", _outProjWeight);

        _outProjBias = Tensor.Empty(new[] { embedDim });
        RegisterParameter("out_proj.bias", _outProjBias);
    }

    public Tensor Forward(Tensor query, Tensor key, Tensor value, Tensor attnMask = null)
    {
        // Input shapes: [seqLen, batch, embedDim]
        int seqLen = query.Shape[0];
        int batch = query.Shape[1];

        // Project Q, K, V
        var q = query.MatMul(_inProjWeight.Slice(0, 0, _embedDim).T()) + _inProjBias.Slice(0, 0, _embedDim);
        var k = key.MatMul(_inProjWeight.Slice(0, _embedDim, 2 * _embedDim).T()) + _inProjBias.Slice(0, _embedDim, 2 * _embedDim);
        var v = value.MatMul(_inProjWeight.Slice(0, 2 * _embedDim, 3 * _embedDim).T()) + _inProjBias.Slice(0, 2 * _embedDim, 3 * _embedDim);

        // Reshape and transpose for multi-head attention
        // [seqLen, batch, embedDim] -> [seqLen, batch*numHeads, headDim]
        q = q.Reshape(new[] { seqLen, batch * _numHeads, _headDim });
        k = k.Reshape(new[] { seqLen, batch * _numHeads, _headDim });
        v = v.Reshape(new[] { seqLen, batch * _numHeads, _headDim });

        // Transpose to [batch*numHeads, seqLen, headDim]
        q = q.Permute(new[] { 1, 0, 2 });
        k = k.Permute(new[] { 1, 0, 2 });
        v = v.Permute(new[] { 1, 0, 2 });

        // Compute attention scores
        var scores = q.MatMul(k.Transpose(1, 2)) / (float)Math.Sqrt(_headDim);

        // Apply attention mask if provided
        if (attnMask != null)
            scores = scores + attnMask;

        // Softmax
        scores = scores.Softmax(2);

        // Apply attention to values
        var attnOutput = scores.MatMul(v);

        // Reshape back: [batch*numHeads, seqLen, headDim] -> [seqLen, batch*numHeads, headDim]
        attnOutput = attnOutput.Permute(new[] { 1, 0, 2 });
        // -> [seqLen, batch, embedDim]
        attnOutput = attnOutput.Reshape(new[] { seqLen, batch, _embedDim });

        // Final projection
        var output = attnOutput.MatMul(_outProjWeight.T()) + _outProjBias;

        return output;
    }
}

/// <summary>
/// Average pooling 2D layer
/// </summary>
public class AvgPool2d : Module
{
    private int _kernelSize;
    private int _stride;
    private int _padding;

    public AvgPool2d(int kernelSize, int stride = -1, int padding = 0)
    {
        _kernelSize = kernelSize;
        _stride = stride == -1 ? kernelSize : stride;
        _padding = padding;
    }

    public Tensor Forward(Tensor input)
    {
        int batch = input.Shape[0];
        int channels = input.Shape[1];
        int inH = input.Shape[2];
        int inW = input.Shape[3];

        float[] resultData = Tensor.Backend.AvgPool2D(
            input.Data, batch, channels, inH, inW,
            _kernelSize, _kernelSize, _stride, _stride, _padding, _padding);

        int outH = (inH + 2 * _padding - _kernelSize) / _stride + 1;
        int outW = (inW + 2 * _padding - _kernelSize) / _stride + 1;
        return Tensor.FromArray(resultData, batch, channels, outH, outW);
    }
}

/// <summary>
/// Sequential container that chains modules together
/// </summary>
public class Sequential : Module
{
    public List<Module> Layers { get; } = new();

    public void Add(Module layer)
    {
        int index = Layers.Count;
        Layers.Add(layer);
        RegisterModule(index.ToString(), layer);
    }

    public Tensor Forward(Tensor input)
    {
        foreach (var layer in Layers)
        {
            input = layer switch
            {
                Linear lin => lin.Forward(input),
                Conv2d conv => conv.Forward(input),
                BatchNorm2d bn => bn.Forward(input),
                AvgPool2d pool => pool.Forward(input),
                LayerNorm ln => ln.Forward(input),
                ReLU relu => relu.Forward(input),
                QuickGELU gelu => gelu.Forward(input),
                Identity id => id.Forward(input),
                _ => throw new NotImplementedException($"Unknown layer type in Sequential: {layer.GetType().Name}")
            };
        }
        return input;
    }
}

/// <summary>
/// Identity layer: returns input unchanged
/// </summary>
public class Identity : Module
{
    public Tensor Forward(Tensor input) => input;
}

/// <summary>
/// ReLU activation: max(0, x)
/// </summary>
public class ReLU : Module
{
    public Tensor Forward(Tensor input)
    {
        return input.Clamp(0, float.MaxValue);
    }
}

/// <summary>
/// QuickGELU activation: x * sigmoid(1.702 * x)
/// </summary>
public class QuickGELU : Module
{
    public Tensor Forward(Tensor input)
    {
        var sigmoid = (input * 1.702f).Sigmoid();
        return input * sigmoid;
    }
}
