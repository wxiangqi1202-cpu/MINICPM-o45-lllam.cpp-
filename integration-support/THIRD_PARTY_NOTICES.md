# Third-Party Notices

This integration package interoperates with the official MiniCPM-o Demo:

- Repository: https://github.com/OpenBMB/MiniCPM-o-Demo
- Tested commit: `50b0865c819c2f0ca24ec7994e05044e5f39d451`
- Local change: `patches/minicpm-o-demo-backend-keepalive.patch`

The patch adds one `websockets.connect()` option to the Demo runtime client. It prevents the internal Worker-to-Backend connection from timing out while the C++ backend performs its first model initialization. The upstream repository at the tested commit does not contain a standalone root license file; this package does not redistribute that repository or any model files. Obtain the Demo directly from the repository above and follow its applicable terms and notices.
