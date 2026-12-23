# Draft for ML Drift: the range of a dynamically quantized input always includes the first position's first value

Not filed. A draft of an issue for github.com/google-ai-edge/ml-drift.

## Summary

The asymmetric dynamic quantization of a layer's input takes each position's minimum and maximum
over its channels. The two start not from that position's first channel but from the tensor's:
`Read(0, 0, 0).x`. So every position's range is widened to include one value of the first
position, and where that value lies outside the position's own range, its 8-bit steps are coarser
than they need be. The values stay in range; what is lost is precision.

## Where

`ml_drift/common/kernels/quantize_and_dequantize.cc`, at 22c0ba79714 (and on `main` on
2026-12-23):

```cpp
    c += "  SrcType min_value = args.src_tensor.Read(0, 0, 0).x;\n";
    c += "  SrcType max_value = min_value;\n";
  }
  c += "  int x_clamped = min(X, args.src_tensor.Width() - 1);\n";
  c += "  int y_clamped = min(Y, args.src_tensor.Height() - 1);\n";
```

The tests do not see it, because their reference does the same
(`tests/quantize_and_dequantize_test_util.cc`, in `QuantizationUint8Test` and
`QuantizationInt8Test`):

```cpp
        float min_value = src_tensor.data[0];
```

## A fix

The two clamped coordinates moved above, then

```cpp
    c += "  SrcType min_value = args.src_tensor.Read(x_clamped, y_clamped, 0).x;\n";
```

and in both references

```cpp
        float min_value = src_tensor.data[src_tensor.shape.LinearIndex({b, h, w, 0})];
```

Not built or run by us: found by reading.

## Where it is reached

LiteRT's `allow_src_quantized_fc_conv_ops`, which rounds the inputs of large fully connected
layers. With `litert-community/gemma-4-E2B-it-litert-lm` on an Apple M5 (LiteRT 727e05e58ba, its
prebuilt Metal accelerator), that option is what parts a prefill of one token from a decode of
it: by 4.05 of a largest logit of 27.4, and by 0 with the option off. That is the option's
documented loss together with this fault; we have not measured the fault's share.
