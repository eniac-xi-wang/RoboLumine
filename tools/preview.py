"""Serve the project page on loopback with single byte-range support for MP4 seeking."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit
import re
import sys


class Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.limit = None
        path = Path(self.translate_path(urlsplit(self.path).path)).resolve()
        if not path.is_relative_to(Path(self.directory).resolve()):
            return self.send_error(404)
        if path.suffix != '.mp4' or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
        start, end = 0, size-1
        if match:
            a,b = match.groups()
            if a:
                start = int(a)
                if b:
                    end = min(end,int(b))
            elif b:
                start = max(0,size-int(b))
            if start > end or not (a or b):
                self.send_response(416)
                self.send_header('Content-Range',f'bytes */{size}')
                self.end_headers()
                return None
        stream = path.open('rb')
        stream.seek(start)
        self.limit = end-start+1
        self.send_response(206 if match else 200)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        if match:
            self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length',str(self.limit))
        self.end_headers()
        return stream

    def copyfile(self, source, outputfile):
        try:
            if self.limit is None:
                return super().copyfile(source, outputfile)
            remaining = self.limit
            while remaining:
                data = source.read(min(65536, remaining))
                if not data:
                    break
                outputfile.write(data)
                remaining -= len(data)
        except (BrokenPipeError,ConnectionResetError):
            pass


if __name__=='__main__':
    directory = Path(__file__).resolve().parents[1] / 'docs'
    port = int(sys.argv[1]) if len(sys.argv)>1 else 8875
    with ThreadingHTTPServer(('127.0.0.1',port),partial(Handler,directory=directory)) as server:
        print(f'http://127.0.0.1:{port}/', flush=True)
        server.serve_forever()
