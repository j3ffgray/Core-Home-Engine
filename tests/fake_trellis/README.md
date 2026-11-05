Stand-ins for `torch`, `xformers`, `trellis2` and `o_voxel` with the same names and call shapes the
mesh worker uses, so `tests/test_mesh.py` can run the worker's real (non-mock) TRELLIS.2 code path
on a machine with no GPU. They are only ever put on the worker subprocess's `sys.path` (through
`--trellis-dir`), never imported by the test process itself.
