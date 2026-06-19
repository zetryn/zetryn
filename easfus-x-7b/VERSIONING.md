# Zetryn Versioning Policy

## Naming Convention

```
HuggingFace  : zetryn/{model}-x-{MAJOR}.0-{size}b
               zetryn/{model}-lx-{MAJOR}.0-{size}b
GitHub branch: stable/{model}-x-{MAJOR}.0
               dev/{model}-x-{MAJOR}.{MINOR}-alpha
               dev/{model}-x-{MAJOR}.{MINOR}-beta
Git tag      : v{MAJOR}.{MINOR}
```

### Examples

```
zetryn/easfus-x-1.0-7b      ← HuggingFace stable
zetryn/easfus-x-2.0-7b      ← HuggingFace stable (next major)
zetryn/medifus-lx-1.0-14b   ← HuggingFace stable
zetryn/hardes-x-1.0-32b     ← HuggingFace stable
```

---

## Version Numbering

| Component | When to increment | Example |
|-----------|-------------------|---------|
| **MAJOR** | New base model, architecture change, paradigm shift | 1.0 → 2.0 |
| **MINOR** | More data, better fine-tune, minor capability add | tracked via git tag only |

Only **MAJOR** versions get a new HuggingFace repo name.
MINOR versions are tracked as git tags (`v1.1`, `v1.2`) within the same branch.

---

## Release Lifecycle

```
[dev branch: alpha]
      ↓  internal testing
[dev branch: beta]
      ↓  extended QA, eval benchmark
[stable branch + HuggingFace push]   ← zetryn/easfus-x-{N}.0-7b
      ↓  (when next MAJOR is ready)
[deprecated on HuggingFace]          ← WARNING banner + deprecated tag
      ↓  90 days grace period
[deleted from HuggingFace]           ← all history preserved on GitHub
```

---

## HuggingFace Deprecation Process

When a model enters deprecation, the model card is updated with:

```yaml
# model card YAML frontmatter
tags:
  - deprecated
```

```markdown
> [!WARNING]
> **Deprecated.** This model will be removed on {DATE} (90 days from {DEPRECATION_DATE}).
> Please migrate to [zetryn/easfus-x-{N+1}.0-7b](https://huggingface.co/zetryn/easfus-x-{N+1}.0-7b).
```

Steps:
1. Push new stable version to HuggingFace
2. Add `deprecated` tag + warning banner to old model card
3. Announce on model card changelog
4. After 90 days → delete old repo

---

## GitHub Branch Structure

```
zetryn/easfus-x (repo)
├── stable/
│   ├── easfus-x-1.0          ← frozen, production
│   └── easfus-x-2.0          ← frozen, production
└── dev/
    ├── easfus-x-2.1-alpha    ← active development
    └── easfus-x-2.1-beta     ← QA testing
```

Git tags mark exact training checkpoints:
```
v1.0   → first stable release
v1.1   → improved dataset (not pushed to HF as separate repo)
v1.2   → better eval score
v2.0   → major release → new HF repo zetryn/easfus-x-2.0-7b
```

---

## Model Family Roadmap

| Model | Size | Status |
|-------|------|--------|
| `easfus-x-1.0-7b` | 7B | In development |
| `easfus-lx-1.0-7b` | 7B | Planned |
| `medifus-x-1.0-14b` | 14B | Planned |
| `medifus-lx-1.0-14b` | 14B | Planned |
| `hardes-x-1.0-32b` | 32B | Planned |
| `hardes-lx-1.0-32b` | 32B | Planned |
