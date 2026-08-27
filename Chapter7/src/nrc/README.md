# NRC shader architecture

Chapter 7 keeps the inherited `vk_gltf_renderer` shader graph as a compatibility
boundary and exposes the NRC-specific implementation as one Slang module. This
refactor is deliberately limited to language structure: it does not change the
estimator, training policy, descriptor ABI, or renderer behavior.

## Module organization

`nrc.slang` is the only importable NRC module. Its implementation is divided
into cohesive source files with Slang's semantic `__include` mechanism:

```text
nrc.slang                         module nrc
  |-- nrc/records.slang           implementing nrc
  |-- nrc/encoders.slang          implementing nrc
  |-- nrc/features.slang          implementing nrc
  |-- nrc/estimator.slang         implementing nrc
  `-- nrc/network.slang           implementing nrc

gltf_pathtrace.slang
  `-- #include nrc_renderer_adapter.h.slang   renderer compatibility boundary

nrc_cache_query.comp.slang
nrc_record_complete.comp.slang
nrc_train.comp.slang
  `-- import nrc
```

`__include` adds implementation files to a Slang module. It is not a textual
preprocessor include: each file has isolated preprocessor state, is included
exactly once, and declares `implementing nrc`. Only the primary `nrc.slang`
file owns the `#language slang 2026` directive and can be imported.

`nrc_renderer_adapter.h.slang` remains a textual `#include` on purpose. The
inherited renderer depends on preprocessor-configured material headers, so the
adapter owns the existing set-3 resources and translates renderer values into
NRC semantic types. Bound resources and pass entry points stay in their
existing root shaders rather than entering the reusable module.

## Typed records and encoders

`NrcRecord<TPayload>` captures the semantic vertex prefix shared by query and
training records. `QueryRecord` and `TrainingRecord` are aliases specialized
with their respective payloads. Under Vulkan scalar layout their physical leaf
offsets and buffer strides remain 80 and 140 bytes. Reflection now describes a
nested generic specialization instead of the former flat structs; the host does
not consume that reflection, so descriptors and allocation sizes are unchanged.

`IEncoder<TInput>` defines one compile-time encoder interface with an associated
output type. `FrequencyEncoder<N>` and `OneBlobEncoder<N>` are reusable scalar
implementations. `NrcFeatureEncoder` composes them and is the sole owner of the
private 64-lane network packing. No runtime interface dispatch is introduced.

## Generic RTXNS network

The RTXNS facade is a stateless generic value type:

```slang
Network<InputCount, HiddenCount, OutputCount, HiddenLayerCount>
```

Its `inference`, `forward`, and `backward` methods hide cooperative-vector types.
The backward method uses RTXNS's Slang-autodiff implementation, including its
cooperative-vector custom derivatives. `NrcNetwork` aliases the existing
`Network<64, 64, 3, 5>` configuration and adds semantic feature/RGB overloads
used by the Chapter 7 passes. RTXNS remains the only backend, so there is no
backend interface without a genuine second implementation.

## Compatibility contract

The refactor preserves:

- all shader entry-point names;
- descriptor set and binding numbers, types, and ordering;
- push-constant field order and size;
- scalar-layout record strides and absolute leaf offsets;
- the RTXNS backend, default dimensions, matrix layout, and precision; and
- the C++ renderer/NRC integration API.

Parameter blocks and generated reflection bindings are intentionally outside
this change. The host constructs Vulkan layouts manually; adopting either would
be a separate host-binding migration.

## Legacy-to-new map

| Previous source/API | Current owner |
|---|---|
| `nrc_common.h.slang` | `nrc/records.slang`: semantic and buffer-facing records |
| `nrc_features.slang` | `nrc/encoders.slang` plus `nrc/features.slang` |
| estimator helpers in `nrc_patch_pathtrace.slang` | `nrc/estimator.slang` |
| renderer-dependent patch code | `nrc_renderer_adapter.h.slang` |
| inference/training RTXNS facades | generic `Network` in `nrc/network.slang` |

The compute pass files remain small entry-point wrappers with explicit Vulkan
bindings. `nrc_shader_compile_test` instantiates the generic record, encoder,
inference, forward, and backward paths with the production compiler.
