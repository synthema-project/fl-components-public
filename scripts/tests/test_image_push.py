"""Exercise push progress, failures and time limits without Docker or a registry."""
import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


def load_images():
    # The Jenkins agent supplies docker-py; these tests need only its interface.
    docker = ModuleType('docker')
    docker.DockerClient = object
    errors = ModuleType('docker.errors')
    for name in ('ImageNotFound', 'APIError', 'BuildError'):
        setattr(errors, name, type(name, (Exception,), {}))
    spec = importlib.util.spec_from_file_location('image_push_test', Path(__file__).parents[1] / 'images.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'docker': docker, 'docker.errors': errors}):
        spec.loader.exec_module(module)
    return module


images = load_images()


class PushTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.config = {'images': [{'name': 'client'}, {'name': 'server'}]}

    def test_push_streams_cli_output_and_logs_before_waiting(self):
        output = io.StringIO()

        def run(command, **kwargs):
            self.assertIn('[INFO] Pushing', output.getvalue())
            self.assertEqual(kwargs, {'check': True, 'timeout': 60})

        with redirect_stdout(output), patch.object(images.subprocess, 'run', side_effect=run) as execute:
            images.push_images(self.client, self.config, 'release', 'registry/fl/', timeout=60)
        self.assertEqual([call.args[0] for call in execute.call_args_list], [
            ['docker', 'push', 'registry/fl/client:release'],
            ['docker', 'push', 'registry/fl/server:release']])
        self.assertEqual(output.getvalue().count('[OK] Successfully pushed'), 2)

    def test_failure_or_timeout_stops_before_next_image(self):
        for error in (subprocess.CalledProcessError(1, ['docker', 'push']),
                      subprocess.TimeoutExpired(['docker', 'push'], 60)):
            with self.subTest(error=type(error).__name__), redirect_stdout(io.StringIO()) as output, \
                    patch.object(images.subprocess, 'run', side_effect=error) as execute:
                with self.assertRaises(RuntimeError):
                    images.push_images(self.client, self.config, 'release', 'registry/fl', timeout=60)
                execute.assert_called_once()
                self.assertNotIn('[OK]', output.getvalue())

    def test_invalid_inputs_fail_before_docker(self):
        for tag, registry, timeout in [('', 'registry', 60), ('release', '', 60), ('release', 'registry', 0)]:
            with self.assertRaises(ValueError):
                images.push_images(self.client, self.config, tag, registry, timeout)
        self.client.images.get.assert_not_called()

    def test_tag_failure_does_not_push(self):
        self.client.images.get.return_value.tag.return_value = False
        with redirect_stdout(io.StringIO()), patch.object(images.subprocess, 'run') as execute:
            with self.assertRaises(RuntimeError):
                images.push_images(self.client, self.config, 'release', 'registry')
            execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()
