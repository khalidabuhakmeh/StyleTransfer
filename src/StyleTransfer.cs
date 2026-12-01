using Meziantou.Framework.Imaging;
using Microsoft.ML.OnnxRuntime;

namespace ONNX.FastNeuralStyleTransfer;

public static class StyleTransfer
{
    const int Size = 224;
    const int Plane = Size * Size;

    public static Image<Rgb24> Process(Image<Rgb24> original, string model)
    {
        // Crop-to-fill to a 224x224 square. Resize mutates in place, so work on a clone.
        using var image = original.Clone();
        image.Resize(new ResizeOptions(Size, Size) { Mode = ResizeMode.Cover });

        var pixels = new Rgb24[Plane];
        image.Frames[0].CopyPixelDataTo(pixels);

        // The model wants planar NCHW floats: all red values, then all green, then all blue (0-255).
        var input = new float[3 * Plane];
        for (var i = 0; i < Plane; i++)
        {
            input[i] = pixels[i].R;
            input[Plane + i] = pixels[i].G;
            input[2 * Plane + i] = pixels[i].B;
        }

        using var sessionOptions = new SessionOptions { LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR };
        using var session = new InferenceSession(Path.Combine(AppContext.BaseDirectory, "model", model), sessionOptions);
        using var inputTensor = OrtValue.CreateTensorValueFromMemory(input, [1, 3, Size, Size]);
        using var runOptions = new RunOptions();
        using var results = session.Run(
            runOptions,
            new Dictionary<string, OrtValue> { ["input1"] = inputTensor },
            session.OutputNames);

        var output = results[0].GetTensorDataAsSpan<float>();
        for (var i = 0; i < Plane; i++)
        {
            pixels[i] = new Rgb24(
                FloatPixelValueToByte(output[i]),
                FloatPixelValueToByte(output[Plane + i]),
                FloatPixelValueToByte(output[2 * Plane + i]));
        }

        return Image.ImportPixelData<Rgb24>(pixels, Size, Size);
    }

    static byte FloatPixelValueToByte(float pixelValue) =>
        (byte) Math.Clamp(pixelValue, 0, 255);
}
