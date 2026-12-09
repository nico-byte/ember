# Changelog

All changes to Ember, by version. `scripts/release.py` writes this file from the git history. Do not edit it by hand.

## Unreleased

- Docs: use the new repository name (nico-byte/ember) ([7085c73](https://github.com/nico-byte/ember/commit/7085c735c2453f1d0557ee1a432985467c01634c))
- Add documentation site on GitHub Pages ([2a6365e](https://github.com/nico-byte/ember/commit/2a6365e9c7add9175703ce66829edd133e960f3a))
- Vectorize transposed B packing with in-register tile transposes ([4c07afa](https://github.com/nico-byte/ember/commit/4c07afa3cdb5c3674632fcefe0ef67411c4dfaf3))
- Add a NIST SD19 digits experiment for large matmuls ([d5407a5](https://github.com/nico-byte/ember/commit/d5407a5891d552a79dda23e2bbc6a95db09036e4))
- Add matmul_nt; stop copying the weight in Linear.forward ([8470643](https://github.com/nico-byte/ember/commit/8470643d3036229c4d7177959878aba6d23c34ff))
- Rename examples to experiments; document the kernel and results ([5ea3939](https://github.com/nico-byte/ember/commit/5ea393956780e6e96399d46cab336f626ad602fd))
- Pack A as row-major panels; count whole panels in the grid split ([b0751c1](https://github.com/nico-byte/ember/commit/b0751c1d5cbb7c4117b62216d67777fe9ef3cd16))
- Derive GEMM block sizes from the machine's caches at run time ([dacd794](https://github.com/nico-byte/ember/commit/dacd79488d8b62cc9c005b2773ffd55d4dc6565f))
- Overwrite C in the first K-block; skip zero-filling matmul outputs ([e94b805](https://github.com/nico-byte/ember/commit/e94b805420fa5f7a99ab185a836a29e039ac9964))
- Use all logical CPUs for large matmuls ([a9b848e](https://github.com/nico-byte/ember/commit/a9b848ebe0459e1f2d4bdcbd64c5bc5676b76901))
- Add MNIST training example; loss, SGD and faster transpose ([f0b9b9c](https://github.com/nico-byte/ember/commit/f0b9b9cd89ca1404f5c57959882b1f42149af186))
- Pick matmul worker count by size; fair numpy/torch benchmark ([ad47053](https://github.com/nico-byte/ember/commit/ad47053614d1d0a7f3332bd4bf32c8887e3e2300))
- Use a single parallel region per matmul ([1d797d0](https://github.com/nico-byte/ember/commit/1d797d00cc620b3a38b0e2d466a83d8278774053))
- Update benchmark results for Ember on Mojo 1.2.0 ([3d77a35](https://github.com/nico-byte/ember/commit/3d77a35daf533822da70af46bd3d3469981b6638))
- Rename package to Ember ([0a43451](https://github.com/nico-byte/ember/commit/0a434513e9ac54b01035abc8def20d54f76fcc1e))
- Port to Mojo 1.2.0 ([41c5ccd](https://github.com/nico-byte/ember/commit/41c5ccdb2b61ebdcba84e2ac7a93d2a6333ea79f))
- Downgraded mojo version again due to conversion issues between python and mojo types ([92dbdaf](https://github.com/nico-byte/ember/commit/92dbdaf2a4f444a10bcb390c59910cfcd724733a))
- Updated to nightly mojo version, added torch to benchmark and fixed issue with uninitialized tensors ([c46606d](https://github.com/nico-byte/ember/commit/c46606dc6707af84c279f5dc8b142487d6c9476c))
- Added benchmarking of matmul ([f7ccf2c](https://github.com/nico-byte/ember/commit/f7ccf2ce9a4c28ec401f0c89e9f84c3801a2942e))
- Tensor transposing now to row-major for right matmul, added test for transposed matmul, cleaned main.mojo and main.py ([d36a0b3](https://github.com/nico-byte/ember/commit/d36a0b3802b26120881156a0e144560a07872904))
- Updated matmul params for m4 mac ([eec713d](https://github.com/nico-byte/ember/commit/eec713dd05f698a58a93e566ac23cc35350f2d41))
- Implemented better matmul and Tensor, almost upated everything ([c35fb48](https://github.com/nico-byte/ember/commit/c35fb48b01b17d507f408de8533d911cf7890f9d))
- Fixed tiled matmul and vibecoded some more testing ([a148bbe](https://github.com/nico-byte/ember/commit/a148bbea2d1bfc56ccf25f527dd8036c5ea1b7e0))
- Added PyTorch like matmul behaviour + testing for it ([d1a9869](https://github.com/nico-byte/ember/commit/d1a98690e09312ed489a894cb6217201fc3666d6))
- Using np.ones instead of np.random.randn for array creation in python matmul baseline ([259f860](https://github.com/nico-byte/ember/commit/259f860cfedf9c7937adc321ee06b55ca1166992))
- initial commit ([a55cde8](https://github.com/nico-byte/ember/commit/a55cde8fcc23c28b3f3d9ea5ddc798e8c9094faf))
