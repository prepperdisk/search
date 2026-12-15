Prepper Disk Search: page plus on-device reranking model

prepper-disk-search.html   the search page
lib/                       Transformers.js 3.8.1 and the plain ONNX Runtime
                           WebAssembly runtime (ort-wasm-simd-threaded.mjs/.wasm)
models/                    the reranking model goes here (run get-model.sh once,
                           or keep the models/ folder you already have)

Install: copy the page and the lib/ folder into the same folder on the Pi
(for example /home/prepper-search/), next to models/.

Upgrading from the earlier bundle: the two old runtime files,
  lib/ort-wasm-simd-threaded.jsep.mjs
  lib/ort-wasm-simd-threaded.jsep.wasm
are no longer used and can be deleted. That build made Safari (and every
iPhone/iPad browser) spend minutes and gigabytes compiling it. The plain
build in this bundle gives identical scores at full speed in every browser.
