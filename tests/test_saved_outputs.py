"""Test package integrity, safe installation and resumable downloads."""
from pathlib import Path
import hashlib
import io
import tempfile
import tarfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from Download_Data.prepare import install_archive, download, sha256


class SavedOutputTests(unittest.TestCase):
    def make_archive(self, root, content=b'feature bytes'):
        name='Outputs/experts/sentnob/1/mbert/fold0/exports/test_mean.npy'
        archive=root/'outputs.tar.gz'
        with tarfile.open(archive,'w:gz') as target:
            member=tarfile.TarInfo(name);member.size=len(content)
            target.addfile(member,io.BytesIO(content))
        return archive,{'name':archive.name,'files':[{'path':name,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}]}

    def test_install_does_not_overwrite_other_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive,entry=self.make_archive(root)
            install_archive(root,archive,entry)
            output=root/entry['files'][0]['path']
            self.assertEqual(output.read_bytes(),b'feature bytes')
            install_archive(root,archive,entry)
            output.write_bytes(b'new experiment')
            with self.assertRaises(FileExistsError):install_archive(root,archive,entry)
            self.assertEqual(output.read_bytes(),b'new experiment')

    def test_bad_hash_and_path_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive,entry=self.make_archive(root)
            entry['files'][0]['sha256']='0'*64
            with self.assertRaises(ValueError):install_archive(root,archive,entry)
            self.assertFalse((root/'Outputs/experts').exists())
            from Download_Data.prepare import validate_path
            with self.assertRaises(ValueError):validate_path(root,'Outputs/experts/../../escaped.txt')

    def test_download_resumes_with_range(self):
        data=b'published expert outputs'*300
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                offset=int(self.headers.get('Range','bytes=0-').split('=')[1].split('-')[0])
                self.send_response(206 if offset else 200);self.end_headers();self.wfile.write(data[offset:])
            def log_message(self,*args):pass
        server=HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'data.tar.gz'
                path.with_suffix('.gz.part').write_bytes(data[:41])
                expected={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
                download(f'http://127.0.0.1:{server.server_port}/data',path,expected)
                self.assertEqual(path.read_bytes(),data)
        finally:server.shutdown();server.server_close();thread.join()
