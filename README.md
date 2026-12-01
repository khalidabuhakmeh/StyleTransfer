# ONNX.FastNeuralStyleTransfer-Demo

Sample code that runs ONNX Model Zoo models from C#: fast neural style transfer (five styles) and 3x super resolution.
It uses [Microsoft.ML.OnnxRuntime](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime) for inference and
[Meziantou.Framework.Imaging](https://www.nuget.org/packages/Meziantou.Framework.Imaging) (MIT, fully managed) for
loading, resizing, and saving images. Targets .NET 10.

## Run it

```bash
cd src
dotnet run                      # styles input/cat.png
dotnet run -- path/to/photo.jpg # or any PNG/JPEG you like
```

Results are written to `src/output/` (`mosaic_cat.png`, `candy_cat.png`, `pointilism_cat.png`,
`rain-princess_cat.png`, `udnie_cat.png`, and `super-resolution_cat.png`). No extra install is needed on macOS, Windows, or Linux:
the ONNX Runtime native library ships in the NuGet package (the old Homebrew workaround is gone).

## Models

The `.onnx` files in `src/model/` come from the ONNX Model Zoo, mirrored on Hugging Face at
<https://huggingface.co/onnxmodelzoo>, for example
[onnxmodelzoo/mosaic-9](https://huggingface.co/onnxmodelzoo/mosaic-9). The original source is
<https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style>.

Style models take an `input1` tensor of shape `[1, 3, 224, 224]` (RGB, 0-255 floats) and return the same shape.
The super resolution model takes an `input` tensor of shape `[1, 1, 224, 224]` (luma) and returns `[1, 1, 672, 672]`.

## Sample input/output

![](src/input/thiscatdoesnotexist_01.jpg)

![](src/output/expected_thiscatdoesnotexist_01_mosaic.jpg)

## Special Thanks

- Gerardo Lijs for the initial code sample
- Gérald Barré for Meziantou.Framework.Imaging. The first version of this sample used SixLabors ImageSharp.
