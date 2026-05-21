# GitHub Upload Checklist

Use this checklist before publishing the repository.

## Keep

- `README.md`
- `README.zh-CN.md`
- `.gitignore`
- `.env.example`
- `pyproject.toml`
- `configs/`
- `docs/`
- `scripts/`
- `src/`
- `archives/README.md`
- `.gitkeep` placeholders under `data/`, `outputs/`, and `third_party/`

## Do Not Upload

- `data/raw/`
- `data/interim/`
- `data/processed/`
- `outputs/`
- `archives/results/`
- `third_party/`
- `.tools/`
- `.conda-envs/`
- `.runtime/`
- model weights, generated meshes, numpy arrays, and private reports

## Commands

```bash
git status --short
git status --ignored --short
```

If the local repository metadata is missing or invalid:

```bash
rmdir .git
git init
git add README.md README.zh-CN.md .gitignore .env.example pyproject.toml configs docs scripts src archives/README.md data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep outputs/.gitkeep third_party/.gitkeep
git status --short
```
