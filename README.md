# tangocr

Go image measurements and TANGO functions for handwritten digits. For an end-to-end classifier with rules, dataset layout and evaluation results, see [toulminhq/mnist](https://github.com/toulminhq/mnist).

## Extract features

[codeblock.Image](go/pkg/codeblock/types.go) stores a 28 × 28 image as 784 row-major bytes with white strokes on a black background. Given an image slice, [Extract](go/pkg/codeblock/extract.go) returns one 587-component vector per image.

```go
import "github.com/toulminhq/tangocr/go/pkg/codeblock"

func features(pixels [784]byte) codeblock.Features {
    return codeblock.Extract([]codeblock.Image{codeblock.Image(pixels)})[0]
}
```

The snippet illustrates the input shape. Some channels depend on the other images in a batch. To reproduce the original scaling, keep dataset order and use consecutive batches of 200. For the larger observation set used by the MNIST system, follow its [ranking code](https://github.com/toulminhq/mnist/blob/main/pkg/dataset/rank_digits.go) and [MeasureStrokes](go/pkg/vision/strokes.go).

## Review a close call

[Review.tango.md](tango/ocrdemo/Review.tango.md) starts with a prediction and ten scored options per sample. It ranks candidates using the mean of three views and marks a sample for review when the top two are within 0.05 and include the current prediction. This workflow sets `selected` and leaves the prediction unchanged. [vision.Funcs](go/pkg/vision/funcs.go) lists the registered functions and their inputs. The repository includes other experimental scoring functions. Each application selects which ones to invoke.

## Run the Go tests

Use Go 1.27.5 and Git. Start in an empty directory. The [module](go/go.mod) resolves Toulmin through a local replacement, so keep the two repositories side by side.

```sh
git clone https://github.com/toulminhq/toulmin.git
git clone https://github.com/toulminhq/tangocr.git
cd tangocr/go
GOWORK=off go test ./...
```

When importing `github.com/toulminhq/tangocr/go` from another module, include both Go modules in your workspace. Dependency modules' local replacements do not propagate to the importing module.

## Check the TANGO examples

Install the [TANGO CLI](https://github.com/toulminhq/tango) and ensure `tango` is on PATH. Continue from the previous directory. The following commands create a shared workspace in the checkout parent. For an existing workspace, use `go work use` instead of `go work init` and add only missing modules.

```sh
cd ../..
for lib in tangostd tangobiz tangoweb tangocore; do
  git clone "https://github.com/toulminhq/$lib.git"
done
go work init ./toulmin/go ./tangocr/go ./tangostd/go ./tangobiz/go ./tangoweb/go ./tangocore/go
cd tangocr/go
GOWORK=auto tango check md ../tango/ocrdemo
```

## Contributors

[Park Jun Woo](https://github.com/park-jun-woo) leads design and development. [OpenAI Codex](https://github.com/codex) contributed to the implementation and documentation.

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for dependency attribution.
