# Lossless prefill transport

The TCP and libp2p executors can compress intermediate activations between different hosts. The receiver restores exactly the bytes the existing wire encoder produced. No model, KV, sampler or layer computation changes are required.

## Enable or disable

Build the executors with the Zstandard and zlib development headers and libraries installed. CMake discovers them automatically. Look for `OpenGP: lossless activation compression available` during configuration. Without either dependency the build uses raw transport. Use `-DOPENGP_ACTIVATION_COMPRESSION=OFF` for a raw-only build.

Run the coordinator from this checkout. The head and each worker default to `communicator.activation_compression` enabled. Set it to `false` in the head JSON or use `--no-activation-compression` on the head to disable compression throughout the session. Disabling it on a worker disables both adjacent links. No changes are needed in existing JSON files.

Each executor advertises codec support and a session-scoped host tag during transport preparation. The coordinator enables each forward edge only when both endpoints advertise the same codec and different host tags. It recomputes the flags for neighbor updates and replacement workers. Missing capabilities or an older coordinator leave the edge raw. Keep all nodes on compatible ACK and replay protocols.

A single-stage run bypasses transport. Processes with the same hostname skip compression. For containers with different hostnames on one physical device, set `node.activation_host_id` to the same nonempty string on those processes. For distinct devices with identical hostnames, assign unique labels. The override is local to each node.

The session log prints the codec for each eligible outgoing edge. A line such as `[Activation] Prefill payload 52224 -> 45759 bytes` records a successful compressed transmission. Those numbers exclude the fixed header and positions. Compare the same topology with compression disabled to assess latency. A reduction in bytes does not guarantee a faster link.

## Precision and scope

- The existing default converts stage outputs to FP16. Compression preserves those FP16 words, including signed zeros and any exceptional values. To preserve the original FP32 boundary values use `--wire-dtype fp32 --final-dtype fp32`. Keep the sampler location fixed in comparisons.
- Only step-zero intermediate packets with at least two rows and at least 4096 payload bytes are candidates. The threshold is a conservative starting point. The sender discards any result that fails to shrink, including checksum overhead.
- Single-row decode, ACKs, final vectors, sampled tokens and recovery replay stay raw. Checkpoint batches always use the original v1 frame. The ACK deadline input is the actual transmitted payload plus positions, including after raw fallback or a retry.

## Wire layout

Raw frames retain OGPA v1. A negotiated compressed frame uses the same 40-byte header with version 2, type 1, byte 7 equal to 2 and the encoded payload length at offset 36. Position IDs are unchanged. The little-endian codec identifier is `split-zstd-crc32-v1`.

| Section | FP16 | FP32 |
|---|---|---|
| Literal half | Byte 0 of each word | Bytes 0 and 1 of each word in pairs |
| Single Zstd level 1 frame | Byte 1 of each word | All byte 2 values followed by all byte 3 values |
| Trailer | CRC32 of the original payload, 4 bytes | Same |

The receiver checks eligibility, encoded and reconstructed lengths, the configured message limit, exact Zstd frame size, and the payload checksum. An invalid frame fails receipt before the normal activation decoder and delivery ACK. The CRC detects accidental payload corruption. It does not authenticate the peer or cover the header and positions.

## Verification

From the worktree root, with the coordinator's Python requirements installed, run

```sh
cmake -S . -B build -DOPENGP_BUILD_TESTS=ON
cmake --build build --target opengp_executor activation_codec_test -j 3
ctest --test-dir build -V
python3 -m unittest discover -s coordinator/tests
```

Check for `compression available: 1` in the C++ test output. The suite also supports raw-only builds. It tests byte equality, raw fallback, damaged frames, storage compatibility, and the buffered stream reader with a local socket pair. The Python tests cover peer selection and capability changes.

For a deployment check, run the same prompt twice on separate hosts with identical model, backend, seed, partition, prompt cache and sampler settings. Toggle compression on the head only. Compare prefill bytes, first-token time, ACK timeouts, and output tokens. Repeat with replacement workers before relying on recovery in production.
