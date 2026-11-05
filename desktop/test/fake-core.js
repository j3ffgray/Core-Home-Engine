"use strict";
// Stands in for `python -m clef_server` in tests: answers /health like CORE and exits 0 on shutdown.
const http = require("node:http");
const port = Number(process.argv[2]);
const mode = process.argv[3] || "ok";
if (mode === "crash") {
  console.error("Traceback (most recent call last):\nModuleNotFoundError: No module named 'fastapi'");
  process.exit(1);
}
console.log("INFO starting fake CORE");
const srv = http.createServer((req, res) => {
  if (req.url === "/health") { res.setHeader("Content-Type", "application/json"); return res.end(JSON.stringify({ status: "ok", version: "0.1.0", services: {} })); }
  if (req.url === "/v1/system/shutdown" && req.method === "POST") {
    if (mode === "stubborn") { res.statusCode = 403; return res.end("{}"); }
    res.statusCode = 202; res.end(JSON.stringify({ shutdown: { state: "shutting_down" }, key: req.headers["x-admin-key"] || null }));
    console.log("INFO shutdown requested");
    return setTimeout(() => srv.close(() => process.exit(0)), 100);
  }
  res.statusCode = 404; res.end("{}");
});
setTimeout(() => srv.listen(port, "127.0.0.1", () => console.log(`INFO listening on ${port}`)), 300);
