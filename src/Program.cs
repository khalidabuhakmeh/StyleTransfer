using Meziantou.Framework.Imaging;
using Meziantou.Framework.Imaging.Formats;
using ONNX.FastNeuralStyleTransfer;

// Usage: dotnet run [path-to-image]   (defaults to input/cat.png)
var imageFilePath = args.Length > 0 ? args[0] : Path.Combine(AppContext.BaseDirectory, "input", "cat.png");
var filename = Path.GetFileNameWithoutExtension(imageFilePath);
Directory.CreateDirectory("output");

var styles = new[]
{
    (name: "mosaic", model: "mosaic.onnx"),
    (name: "candy", model: "candy-9.onnx"),
    (name: "pointilism", model: "pointilism-9.onnx"),
    (name: "rain-princess", model: "rain-princess-9.onnx"),
    (name: "udnie", model: "udnie-9.onnx"),
};

using var image = Image.Load<Rgb24>(imageFilePath);

foreach (var (name, model) in styles)
{
    using var result = StyleTransfer.Process(image, model);
    result.Save($"output/{name}_{filename}.png", new PngEncoder());
    Console.WriteLine($"output/{name}_{filename}.png");
}

using var superResolution = SuperResolution.Process(image);
superResolution.Save($"output/super-resolution_{filename}.png", new PngEncoder());
Console.WriteLine($"output/super-resolution_{filename}.png");
