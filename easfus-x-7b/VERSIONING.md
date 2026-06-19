# Zetryn Versioning Policy

## Naming Convention

```
HuggingFace  : zetryn/{model}-x-{MAJOR}.0-{size}b
               zetryn/{model}-lx-{MAJOR}.0-{size}b
GitHub branch: stable/{model}-x-{MAJOR}.0
               dev/{model}-x-{MAJOR}.{MINOR}-alpha
               dev/{model}-x-{MAJOR}.{MINOR}-beta
Git tag      : v{MAJOR}.0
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

**Stable versions selalu berakhir dengan `.0`** — tidak ada stable 1.1, 1.2, dst.
Minor version hanya dipakai di branch `dev/` sebagai working version menuju stable berikutnya.

| Stable | Dev Working Branch | Keterangan |
|--------|-------------------|------------|
| `stable/easfus-x-1.0` | `dev/easfus-x-0.1-alpha/beta` | Rilis pertama |
| `stable/easfus-x-2.0` | `dev/easfus-x-1.1-alpha/beta` | Major update |
| `stable/easfus-x-3.0` | `dev/easfus-x-2.1-alpha/beta` | Major update |

**Pola:** untuk mencapai stable `N.0`, branch dev menggunakan `(N-1).1`

---

## Release Lifecycle

```
dev/{model}-x-0.1-alpha     ← development pertama
      ↓  internal testing
dev/{model}-x-0.1-beta      ← QA & eval benchmark
      ↓  lulus QA
merge ke main
      ↓
stable/{model}-x-1.0        ← push ke HuggingFace zetryn/{model}-x-1.0-{size}b
      ↓  (saat dev berikutnya siap)
dev/{model}-x-1.1-alpha     ← menuju stable 2.0
      ↓
dev/{model}-x-1.1-beta
      ↓
merge ke main
      ↓
stable/{model}-x-2.0        ← HuggingFace zetryn/{model}-x-2.0-{size}b
      ↓  90 hari setelah stable 2.0 rilis
deprecated zetryn/{model}-x-1.0-{size}b
      ↓  90 hari grace period
deleted dari HuggingFace    ← history tetap ada di GitHub branch stable/
```

---

## HuggingFace Deprecation Process

Ketika model masuk deprecation, model card diupdate dengan:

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
1. Push stable baru ke HuggingFace
2. Tambah `deprecated` tag + warning banner ke model card lama
3. Announce di model card changelog
4. 90 hari kemudian → delete repo lama dari HuggingFace

---

## GitHub Branch Structure

```
zetryn/ (monorepo)
├── main                          ← kode terbaru, base semua branch
├── stable/
│   ├── easfus-x-1.0              ← frozen, production
│   ├── easfus-x-2.0              ← frozen, production
│   ├── easfus-lx-1.0             ← frozen, production
│   └── ...
└── dev/
    ├── easfus-x-0.1-alpha        ← active (menuju stable 1.0)
    ├── easfus-x-0.1-beta         ← QA (menuju stable 1.0)
    ├── easfus-lx-0.1-alpha       ← planned
    └── ...
```

Dev branch **tidak dihapus** setelah merge — disimpan sebagai history permanen.

---

## Contoh Full Roadmap easfus-x

```
dev/easfus-x-0.1-alpha  →  dev/easfus-x-0.1-beta  →  main  →  stable/easfus-x-1.0
dev/easfus-x-1.1-alpha  →  dev/easfus-x-1.1-beta  →  main  →  stable/easfus-x-2.0
dev/easfus-x-2.1-alpha  →  dev/easfus-x-2.1-beta  →  main  →  stable/easfus-x-3.0
```

---

## Model Family Roadmap

| Model | Size | Branch Aktif | Status |
|-------|------|-------------|--------|
| `easfus-x-1.0-7b` | 7B | `dev/easfus-x-0.1-alpha` | 🔄 Training |
| `easfus-lx-1.0-7b` | 7B | — | 📋 Planned |
| `medifus-x-1.0-14b` | 14B | — | 📋 Planned |
| `medifus-lx-1.0-14b` | 14B | — | 📋 Planned |
| `hardes-x-1.0-32b` | 32B | — | 📋 Planned |
| `hardes-lx-1.0-32b` | 32B | — | 📋 Planned |
