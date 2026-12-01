using Meziantou.Framework.Imaging;
using Microsoft.ML.OnnxRuntime;

namespace ONNX.FastNeuralStyleTransfer;

/// <summary>
/// 3x super resolution (224x224 -> 672x672). The model only works on the luma (Y) channel,
/// so the color channels come from a bicubic upscale of the original.
/// </summary>
public static class SuperResolution
{
    const int Size = 224;
    const int ScaledSize = Size * 3;

    public static Image<Rgb24> Process(Image<Rgb24> original)
    {
        using var image = original.Clone();
        image.Resize(new ResizeOptions(Size, Size) { Mode = ResizeMode.Cover });

        var pixels = new Rgb24[Size * Size];
        image.Frames[0].CopyPixelDataTo(pixels);

        var input = new float[Size * Size];
        for (var i = 0; i < input.Length; i++)
            input[i] = Luma(pixels[i]);

        using var sessionOptions = new SessionOptions { LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR };
        using var session = new InferenceSession(Path.Combine(AppContext.BaseDirectory, "model", "super-resolution-10.onnx"), sessionOptions);
        using var inputTensor = OrtValue.CreateTensorValueFromMemory(input, [1, 1, Size, Size]);
        using var runOptions = new RunOptions();
        using var results = session.Run(
            runOptions,
            new Dictionary<string, OrtValue> { ["input"] = inputTensor },
            session.OutputNames);

        var output = results[0].GetTensorDataAsSpan<float>();

        // Bicubic is the default filter. Keep its chroma, swap in the model's luma.
        image.Resize(new ResizeOptions(ScaledSize, ScaledSize) { Mode = ResizeMode.Stretch, Filter = ResamplingFilter.Bicubic });
        var scaled = new Rgb24[ScaledSize * ScaledSize];
        image.Frames[0].CopyPixelDataTo(scaled);

        for (var i = 0; i < scaled.Length; i++)
            scaled[i] = WithLuma(scaled[i], output[i]);

        return Image.ImportPixelData<Rgb24>(scaled, ScaledSize, ScaledSize);
    }

    // JFIF (BT.601 full range) YCbCr, the same math ImageSharp's ColorSpaceConverter used.
    static float Luma(Rgb24 p) => 0.299f * p.R + 0.587f * p.G + 0.114f * p.B;

    static Rgb24 WithLuma(Rgb24 p, float y)
    {
        var cb = 128 - 0.168736f * p.R - 0.331264f * p.G + 0.5f * p.B;
        var cr = 128 + 0.5f * p.R - 0.418688f * p.G - 0.081312f * p.B;
        return new Rgb24(
            ToByte(y + 1.402f * (cr - 128)),
            ToByte(y - 0.344136f * (cb - 128) - 0.714136f * (cr - 128)),
            ToByte(y + 1.772f * (cb - 128)));
    }

    static byte ToByte(float v) => (byte) Math.Clamp(MathF.Round(v), 0, 255);
}
