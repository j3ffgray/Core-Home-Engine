"""TAPNext / TAPNext++ point tracker (PyTorch), vendored from google-deepmind/tapnet.

Source: https://github.com/google-deepmind/tapnet (tapnet/tapnext), commit 730cda1, 2026-09-15.
Licensed under the Apache License, Version 2.0 (see LICENSE in this folder). The model code is
unchanged except for package-relative imports and a guard around torch.export registration.
Vendored so CORE doesn't have to install the full tapnet package (which pulls in JAX).
"""
