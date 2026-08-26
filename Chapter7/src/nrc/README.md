# NRC shader architecture

Chapter 7 keeps the inherited `vk_gltf_renderer` shader graph as a compatibility
boundary and implements the NRC-specific code as Slang modules. This split is
deliberately limited to shader organization: it does not change the estimator,
training policy, network configuration, descriptor ABI, or renderer behavior.

## Module graph

```text
gltf_pathtrace.slang
  -> nrc_renderer_adapter.h.slang     (legacy include boundary; set 3 resources)
       -> nrc.types
       -> nrc.features
       -> nrc.estimator

nrc_cache_query.comp.slang
nrc_record_complete.comp.slang
  -> nrc.types
  -> nrc.network                      (RTXNS inference facade)
       -> nrc.features

nrc_train.comp.slang
  -> nrc.types
  -> nrc.network
  -> nrc.network.training             (RTXNS autodiff facade)

nrc_optimizer.comp.slang
nrc_compose.comp.slang                (self-contained pass entry points)
```

The modules use Slang 2026 language rules and explicit visibility. Public APIs
traffic in semantic records such as `NrcVertexFeatures`, `QueryRecord`,
`PendingTrainingRecord`, and `TrainingSample`. The raw 64-lane feature encoding
is private to the feature type and is consumed through a narrow accessor by the
network facade.

`nrc_renderer_adapter.h.slang` remains a textual include on purpose. The
inherited renderer depends on preprocessor-configured material headers, while
Slang imports have isolated preprocessor state. The adapter translates renderer
values into NRC types and owns the existing path-tracing descriptor globals;
the imported NRC modules do not depend on renderer macros or material types.

## Compatibility contract

The refactor keeps these interfaces unchanged:

- all shader entry-point names;
- descriptor set and binding numbers;
- descriptor types and ordering;
- push-constant field order and size;
- `TrainingRecord` (140 bytes) and `QueryRecord` (80 bytes) field order;
- the RTXNS backend, network dimensions, matrix layout, and precision; and
- the C++ renderer/NRC integration API.

Parameter blocks are not used here because the host constructs Vulkan layouts
manually and does not consume Slang reflection. Introducing parameter blocks
would change descriptor-set organization and require a separate host-binding
migration. Likewise, the RTXNS facade is a concrete module rather than an
interface: Chapter 7 has only one network backend.

## Legacy-to-module map

| Previous source/API | Refactored owner |
|---|---|
| `nrc_common.h.slang` | `nrc.types`: semantic and frozen buffer-facing records |
| `nrc_features.slang` | `nrc.features`: the single authoritative feature encoder |
| estimator helpers in `nrc_patch_pathtrace.slang` | `nrc.estimator`: spread, selection, and record construction |
| renderer-dependent parts of `nrc_patch_pathtrace.slang` | `nrc_renderer_adapter.h.slang`: the one compatibility include |
| `nrc_mlp_rtxns_inference.slang` | `nrc.network`: shared configuration and inference |
| `nrc_mlp_rtxns.slang` | `nrc.network.training`: RTXNS forward/backward facade |

The five compute pass files keep their existing entry points and bound resource
declarations. They now act as thin consumers of the imported modules.

## Data flow

```text
ray generation
  |-- visible prefix -> QueryRecord ---------------------> cache inference
  `-- selected path  -> PendingTrainingRecord
                           `-> TrainingRecord -> completion -> RTXNS training

path prefix + inferred cache contribution -> composition
```

The compute pass files remain small entry-point wrappers with explicit Vulkan
bindings. Pure data conversion, feature encoding, estimator helpers, and network
operations live in importable modules and can be type-checked independently by
the `nrc_shader_compile_test` build target.
