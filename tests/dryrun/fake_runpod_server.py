"""Fake RunPod API for the dry run: GraphQL on /graphql (only ?api_key= is authorised, Bearer answers
401), REST paths answer 404. Every request is appended to the log file without the key.
Usage: python fake_runpod_server.py <port-file> <log-file> <key>"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

PORT_FILE, LOG, KEY = sys.argv[1], sys.argv[2], sys.argv[3]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj, note):
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{self.command} {urlparse(self.path).path} -> {code} {note}\n")
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(404, {"title": "Not Found", "status": 404}, "rest")

    def do_POST(self):
        u = urlparse(self.path)
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if u.path != "/graphql":
            return self.reply(404, {"title": "Not Found", "status": 404}, "rest")
        if parse_qs(u.query).get("api_key") != [KEY]:
            return self.reply(401, {"errors": [{"message": "Unauthorized"}]}, "graphql unauthorised")
        q = json.loads(data)["query"]
        if "clientBalance" in q:
            return self.reply(200, {"data": {"myself": {"clientBalance": 100.0, "currentSpendPerHr": 1.5}}}, "balance")
        if "myself" in q:
            return self.reply(200, {"data": {"myself": {"pods": [{"id": "dryrun-pod-1", "name": "x", "desiredStatus": "RUNNING"}]}}}, "read")
        if "costPerHr" in q:
            return self.reply(200, {"data": {"pod": {"costPerHr": 1.5}}}, "cost")
        if "podStop" in q and "sahte-test-123" in q:
            return self.reply(200, {"errors": [{"message": "pod not found to stop"}], "data": {"podStop": None}}, "podStop FAKE-ID")
        if "podStop" in q and "dryrun-pod-1" in q:
            return self.reply(200, {"data": {"podStop": {"id": "dryrun-pod-1", "desiredStatus": "EXITED"}}}, "podStop REAL-ID stopped")
        return self.reply(200, {"errors": [{"message": "unexpected query"}]}, "other")


srv = HTTPServer(("127.0.0.1", 0), H)
open(PORT_FILE, "w").write(str(srv.server_address[1]))
srv.serve_forever()
