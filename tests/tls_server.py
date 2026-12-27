#!/usr/bin/env python3
"""TLS servers for the self test: each connection's first 100000 bytes are sent back.
Usage: tls_server.py SD_FOLDER. Writes the ports and the test authority there. The keys in tests/tls protect nothing."""
import os, shutil, socket, ssl, sys, threading

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tls")


def serve(sock, context):
    while True:
        raw, _ = sock.accept()
        threading.Thread(target=answer, args=(raw, context), daemon=True).start()


def answer(raw, context):
    try:
        with context.wrap_socket(raw, server_side=True) as s:
            data = b""
            while len(data) < 100000:
                part = s.recv(65536)
                if not part:
                    return
                data += part
            s.sendall(data)
            s.unwrap()
    except OSError:
        pass


ports = []
for cert, version in ("good", ssl.TLSVersion.TLSv1_3), ("good", ssl.TLSVersion.TLSv1_2), ("expired", None), ("other", None):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(os.path.join(here, cert + ".pem"))
    context.set_alpn_protocols(["http/1.1"])
    if version:
        context.minimum_version = context.maximum_version = version
    sock = socket.create_server(("127.0.0.1", 0))
    ports.append(sock.getsockname()[1])
    threading.Thread(target=serve, args=(sock, context), daemon=True).start()
shutil.copy(os.path.join(here, "ca.pem"), sys.argv[1])
with open(os.path.join(sys.argv[1], "tls.tmp"), "w") as f:
    f.write(" ".join(map(str, ports)))
os.rename(os.path.join(sys.argv[1], "tls.tmp"), os.path.join(sys.argv[1], "tls.txt"))
threading.Event().wait()
