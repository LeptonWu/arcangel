# llama.cpp submodule

ArcAngel uses [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
for libmtmd, the model vocabulary API and GGML CPU kernels. The parent
repository records the exact commit in the Git entry for
`third_party/llama.cpp`. The URL and shallow checkout preference live in
[.gitmodules](../.gitmodules).

The initial pin is [08c00f2becc85024ef5cb4d705e402bf9a65b0a0](https://github.com/ggml-org/llama.cpp/commit/08c00f2becc85024ef5cb4d705e402bf9a65b0a0).
Use `git rev-parse :third_party/llama.cpp` to see the pin in your index.

The native vision build initializes an empty submodule automatically. To
prepare an existing checkout for an offline build or a direct Docker
build, run these commands from the ArcAngel root while connected.

```sh
git submodule update --init --depth 1 -- third_party/llama.cpp
git submodule status -- third_party/llama.cpp
```

A leading space means the checkout matches the pin. A leading `+` means
the commit differs. Save any edits inside the submodule before updating.
Do not use `--remote` when reproducing the pinned build.

To intentionally upgrade, check out the desired upstream commit inside
the submodule, then stage `third_party/llama.cpp` in ArcAngel. Rebuild
`inkling-vision`, run the [image checks](../docs/qwen4.md#experimental-image-input)
and review upstream licenses before committing the new pin.

The [upstream MIT license](llama.cpp/LICENSE) and copyright notices
are preserved. See also the [JSON license](llama.cpp/licenses/LICENSE-jsonhpp),
[Wuffs license](llama.cpp/vendor/wuffs/LICENSE), individual notices in
[hash](llama.cpp/vendor/hash), [miniaudio.h](llama.cpp/vendor/miniaudio/miniaudio.h)
and [subprocess.h](llama.cpp/vendor/sheredom/subprocess.h).
