fn main() {
    // Generate strongly-typed Rust ONNX protobuf parser from proto/onnx.proto
    prost_build::compile_protos(&["proto/onnx.proto"], &["proto"])
        .expect("Failed to compile proto/onnx.proto");
    println!("cargo:rerun-if-changed=proto/onnx.proto");

    if let Ok(prefix) = std::env::var("CONDA_PREFIX") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{prefix}/lib");
    }
}
