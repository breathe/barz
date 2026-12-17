//! Runs LiteRT's own `simple_model.tflite` (out = in0 + in1, float[2]) through the raw C API,
//! on the CPU and, where the flake installs an accelerator, on the GPU. This checks that the
//! bindings match the library, and that the accelerator is accepted by the runtime it sits
//! beside.

use barz_litert_sys::*;
use std::ffi::CString;
use std::ptr;

fn ok(status: LiteRtStatus::Type, what: &str) {
    assert_eq!(status, LiteRtStatus::kLiteRtStatusOk, "{what}");
}

fn model_path() -> CString {
    let dir = std::env::var("BARZ_LITERT_TESTDATA")
        .expect("BARZ_LITERT_TESTDATA names LiteRT's test models; the flake's shell sets it");
    CString::new(format!("{dir}/simple_model.tflite")).unwrap()
}

/// Compiles the model for `accelerators` and returns its output for inputs [1, 2] and [10, 20].
fn add(accelerators: LiteRtHwAccelerators::Type) -> Vec<f32> {
    let inputs: [[f32; 2]; 2] = [[1.0, 2.0], [10.0, 20.0]];
    unsafe {
        // LiteRT loads accelerators from the directory it is given, else by bare file name.
        let dir = CString::new(LITERT_LIB_DIR).unwrap();
        let option = LiteRtEnvOption {
            tag: LiteRtEnvOptionTag::kLiteRtEnvOptionTagRuntimeLibraryDir,
            value: LiteRtAny {
                type_: LiteRtAnyType::kLiteRtAnyTypeString,
                __bindgen_anon_1: LiteRtAny__bindgen_ty_1 {
                    str_value: dir.as_ptr(),
                },
            },
        };
        let mut env = ptr::null_mut();
        ok(LiteRtCreateEnvironment(1, &option, &mut env), "create environment");
        let mut model = ptr::null_mut();
        ok(
            LiteRtCreateModelFromFile(env, model_path().as_ptr(), &mut model),
            "load model",
        );

        let mut options = ptr::null_mut();
        ok(LiteRtCreateOptions(&mut options), "create options");
        ok(
            LiteRtSetOptionsHardwareAccelerators(options, accelerators),
            "set accelerators",
        );
        let mut compiled = ptr::null_mut();
        ok(LiteRtCreateCompiledModel(env, model, options, &mut compiled), "compile");
        LiteRtDestroyOptions(options);

        let mut signature = ptr::null_mut();
        ok(LiteRtGetModelSignature(model, 0, &mut signature), "signature");
        let (mut n_in, mut n_out) = (0, 0);
        ok(LiteRtGetNumSignatureInputs(signature, &mut n_in), "inputs");
        ok(LiteRtGetNumSignatureOutputs(signature, &mut n_out), "outputs");
        assert_eq!((n_in, n_out), (2, 1));

        let buffer = |index: usize, input: bool| {
            let mut tensor = ptr::null_mut();
            let mut requirements = ptr::null_mut();
            if input {
                ok(
                    LiteRtGetSignatureInputTensorByIndex(signature, index, &mut tensor),
                    "input tensor",
                );
                ok(
                    LiteRtGetCompiledModelInputBufferRequirements(compiled, 0, index, &mut requirements),
                    "input requirements",
                );
            } else {
                ok(
                    LiteRtGetSignatureOutputTensorByIndex(signature, index, &mut tensor),
                    "output tensor",
                );
                ok(
                    LiteRtGetCompiledModelOutputBufferRequirements(compiled, 0, index, &mut requirements),
                    "output requirements",
                );
            }
            let mut ty = std::mem::zeroed::<LiteRtRankedTensorType>();
            ok(LiteRtGetRankedTensorType(tensor, &mut ty), "tensor type");
            assert_eq!(ty.element_type, LiteRtElementType::kLiteRtElementTypeFloat32);
            assert_eq!((ty.layout.rank(), ty.layout.dimensions[0]), (1, 2));
            let mut buffer = ptr::null_mut();
            ok(
                LiteRtCreateManagedTensorBufferFromRequirements(env, &ty, requirements, &mut buffer),
                "create buffer",
            );
            buffer
        };

        let mut in_buffers = [buffer(0, true), buffer(1, true)];
        let mut out_buffers = [buffer(0, false)];
        for (buffer, values) in in_buffers.iter().zip(&inputs) {
            let mut host = ptr::null_mut();
            ok(
                LiteRtLockTensorBuffer(
                    *buffer,
                    &mut host,
                    LiteRtTensorBufferLockMode::kLiteRtTensorBufferLockModeWrite,
                ),
                "lock input",
            );
            ptr::copy_nonoverlapping(values.as_ptr(), host.cast::<f32>(), values.len());
            ok(LiteRtUnlockTensorBuffer(*buffer), "unlock input");
        }

        ok(
            LiteRtRunCompiledModel(compiled, 0, 2, in_buffers.as_mut_ptr(), 1, out_buffers.as_mut_ptr()),
            "run",
        );

        let mut host = ptr::null_mut();
        ok(
            LiteRtLockTensorBuffer(
                out_buffers[0],
                &mut host,
                LiteRtTensorBufferLockMode::kLiteRtTensorBufferLockModeRead,
            ),
            "lock output",
        );
        let output = std::slice::from_raw_parts(host.cast::<f32>(), 2).to_vec();
        ok(LiteRtUnlockTensorBuffer(out_buffers[0]), "unlock output");

        for buffer in in_buffers.into_iter().chain(out_buffers) {
            LiteRtDestroyTensorBuffer(buffer);
        }
        LiteRtDestroyCompiledModel(compiled);
        LiteRtDestroyModel(model);
        LiteRtDestroyEnvironment(env);
        output
    }
}

#[test]
fn simple_model_adds_on_the_cpu() {
    assert_eq!(add(LiteRtHwAccelerators::kLiteRtHwAcceleratorCpu), [11.0, 22.0]);
}

/// The flake installs an accelerator beside libLiteRt: Google's prebuilt Metal one on macOS,
/// and on Linux LiteRT's WebGPU one (over Vulkan, with the host's driver), built from source. Where no GPU device is visible, as inside
/// a provable check on Linux, Vulkan may offer Mesa's llvmpipe instead, a software device.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn simple_model_adds_on_the_gpu() {
    if !barz_testing::gpu_present() {
        return;
    }
    let sum = barz_testing::on_gpu_hardware(|| add(LiteRtHwAccelerators::kLiteRtHwAcceleratorGpu));
    assert_eq!(sum, [11.0, 22.0]);
}
