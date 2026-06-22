# Hippo Third-Party Sources

This directory contains source dependencies used by Hippo.

## Included Dependency

```text
SEAL-4.1-bs/
```

`SEAL-4.1-bs` is a patched SEAL 4.1 branch required by Hippo's nonlinear
Transformer operators. It is included in this repository because it is not easy
to fetch from standard package managers.

Build it into:

```text
/root/Project-R-main/local-seal41-bs
```

using the commands in the root `README.md`.

## Other Local Sources

Depending on the local checkout, this directory may also contain SEAL 4.3 and
Intel HEXL sources. They can be rebuilt into:

```text
/root/Project-R-main/local
```

Build directories such as `build/`, `build-project-r/`, and install prefixes are
local artifacts and should not be committed.
