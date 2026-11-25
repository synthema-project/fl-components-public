#!/usr/bin/env python3
"""
Docker Image Management Script (Complete Version)

Usage:
    python images.py --mode <build|remove|test|tag|untag|push> [options]

Modes:
    build
        Build Docker images defined in docker_config.json.
        The first image is treated as the base image, which will be built first.
        Options:
            --tag <tag>            Required. Tag for the images (e.g., 1.0.0).
    remove
        Remove all images listed in docker_config.json (including all their tags).
        No additional options required.
    test
        Run tests (e.g., pytest) in images that have "test": true in the config.
        Options:
            --tag <tag>            Required. Tag of the images to test.
    tag
        Assign a new tag to images that currently have an old tag.
        Options:
            --old-tag <old_tag>    Required. Existing tag to look for.
            --new-tag <new_tag>    Required. New tag to assign.
    untag
        Remove a specific tag from all images (but do not remove the image if it has other tags).
        Options:
            --tag <tag>            Required. Tag to remove.
    push
        Push images to a registry (e.g., Docker Hub or a private registry).
        Options:
            --tag <tag>            Required. Tag of the images to push.
            --registry <registry>  Required. Registry prefix (e.g., 'myregistry.com/').

Examples:
    python images.py --mode build --tag 1.0.0
    python images.py --mode remove
    python images.py --mode test --tag 1.0.0
    python images.py --mode tag --old-tag 1.0.0 --new-tag latest
    python images.py --mode untag --tag latest
    python images.py --mode push --tag 1.0.0 --registry myregistry.com/
"""

import argparse
import json
import subprocess
from pathlib import Path
import docker
from docker.errors import ImageNotFound, APIError, BuildError
import os
os.environ["DOCKER_BUILDKIT"] = "1"

# ------------------------------------------------------------------------------
# Parse Arguments
# ------------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        choices=["build", "remove", "test", "tag", "untag", "push"],
        required=True,
        help="Action to perform on Docker images.",
    )
    parser.add_argument(
        "--tag", type=str, help="Tag for the images (or tag to remove)."
    )
    parser.add_argument("--validation-profile", choices=["none", "aml-full", "scd-full"], default="none")
    parser.add_argument(
        "--registry", type=str, help="Registry prefix (required for push)."
    )
    parser.add_argument(
        "--push-timeout", type=int, default=1800,
        help="Maximum seconds for each docker push (default: 1800).",
    )
    parser.add_argument(
        "--old-tag", type=str, help="Old tag (required for mode 'tag')."
    )
    parser.add_argument(
        "--new-tag", type=str, help="New tag (required for mode 'tag')."
    )
    return parser.parse_args()


# ------------------------------------------------------------------------------
# Load Configuration
# ------------------------------------------------------------------------------
def load_config(config_file):
    try:
        with open(config_file, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"[ERROR] Configuration error: {e}")
        exit(1)


# ------------------------------------------------------------------------------
# Path Handling
# ------------------------------------------------------------------------------
def get_context_path(root_dir, image_path):
    """Resolve the absolute path for the Docker build context."""
    resolved_path = root_dir / image_path
    if not resolved_path.exists():
        print(f"[ERROR] Context path does not exist: {resolved_path}")
        exit(1)
    return resolved_path


# ------------------------------------------------------------------------------
# Docker Operations
# ------------------------------------------------------------------------------
def build_image(client, image_def, image_tag, root_dir, base_image=None):
    """Build a Docker image.

    Uses the Docker CLI with BuildKit enabled, since the docker-py SDK does not
    support BuildKit (required by Dockerfiles that use `RUN --mount=...`).
    """
    path = get_context_path(root_dir, image_def["path"])
    full_tag = f"{image_def['name']}:{image_tag}"

    build_args = {"CURRENT_VERSION": image_tag} if image_def.get("buildargs") else {}
    if base_image:
        build_args["BASE_IMAGE"] = base_image

    if image_def["name"] == "synthema-fl-client":
        build_args["VALIDATION_PROFILE"] = os.getenv("VALIDATION_PROFILE", "none")

    cmd = ["docker", "build", "--rm", "--platform", "linux/amd64", "-t", full_tag]
    for key, value in build_args.items():
        cmd += ["--build-arg", f"{key}={value}"]
    if image_def.get('buildargs') or image_def.get('msi'):
        from package_indexes import package_indexes
        for key, value in package_indexes(os.environ).items():
            cmd += ['--build-arg', f'{key}={value}']
        for secret_id, variable in [('synthema_username', 'UV_INDEX_SYNTHEMA_USERNAME'),
                                    ('synthema_password', 'UV_INDEX_SYNTHEMA_PASSWORD')]:
            if os.getenv(variable):
                cmd += ['--secret', f'id={secret_id},env={variable}']
    cmd += ["--file", str(path / "Dockerfile"), str(root_dir)]

    env = {**os.environ, "DOCKER_BUILDKIT": "1"}
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"[ERROR] Failed to build {full_tag}")
        return False

    print(f"[OK] Built image: {full_tag}")
    return True


def tag_image(client, config, old_tag, new_tag):
    """Tag images with a new tag."""
    if not old_tag or not new_tag:
        print("[ERROR] --old-tag and --new-tag are required for tagging.")
        return
    for img in config["images"]:
        old = f"{img['name']}:{old_tag}"
        new = f"{img['name']}:{new_tag}"
        try:
            client.images.get(old).tag(new)
            print(f"[OK] Tagged {old} as {new}")
        except ImageNotFound:
            print(f"[ERROR] Image not found: {old}")
            raise
        except APIError as e:
            print(f"[ERROR] Failed to tag image {old}: {e}")
            raise


def untag_image(client, config, tag):
    """Remove a specific tag from images."""
    if not tag:
        print("[ERROR] --tag is required for untagging.")
        return
    for img in config["images"]:
        try:
            client.images.remove(f"{img['name']}:{tag}")
            print(f"[OK] Removed tag {tag} from {img['name']}")
        except ImageNotFound:
            print(f"[INFO] No tag {tag} on {img['name']}; nothing to remove")
        except APIError as e:
            print(f"[ERROR] Failed to remove tag {tag}: {e}")


def push_images(client: docker.DockerClient, config, tag, registry, timeout=1800):
    """Push with live Docker CLI progress and a bounded time per image."""
    if not tag or not registry:
        raise ValueError('--tag and --registry are required for pushing')
    if timeout <= 0:
        raise ValueError('--push-timeout must be positive')

    for index, img in enumerate(config['images'], 1):
        local_tag = f"{img['name']}:{tag}"
        full_tag = f"{registry.rstrip('/')}/{img['name']}:{tag}"
        print(f"[INFO] Preparing push {index}/{len(config['images'])}: {local_tag} -> {full_tag}", flush=True)
        local_image = client.images.get(local_tag)
        if not local_image.tag(full_tag):
            raise RuntimeError(f'Failed to tag {local_tag} as {full_tag}')
        print(f'[INFO] Pushing {full_tag} (timeout: {timeout}s)', flush=True)
        try:
            # Inherit stdout/stderr so Jenkins sees layer progress and registry
            # errors immediately. Use the same Docker CLI login/context as CI.
            subprocess.run(['docker', 'push', full_tag], check=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f'Push timed out after {timeout}s: {full_tag}; '
                               'inspect Docker daemon and registry connectivity/storage') from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f'Push failed (exit {error.returncode}): {full_tag}; '
                               'see Docker/registry error above') from error
        print(f'[OK] Successfully pushed {full_tag}', flush=True)


def test_images(client: docker.DockerClient, config, tag):
    """Run tests for Docker images that have 'test': true in the configuration."""
    if not tag:
        print("[ERROR] --tag is required for testing images.")
        return

    for img in config["images"]:
        if img.get("test", False):  # Check if 'test' is enabled in the config
            full_tag = f"{img['name']}:{tag}"
            try:
                # Ensure the image exists locally
                client.images.get(full_tag)

                print(f"[INFO] Running tests for image: {full_tag}")
                container = client.containers.run(
                    image=full_tag,
                    command=["python", "-m", "pytest", "tests", "-ra"],
                    detach=True,
                )
                try:
                    # ContainerError only includes stderr; pytest failures normally
                    # go to stdout. Stream both before inspecting the exit status.
                    for chunk in container.logs(stream=True, follow=True, stdout=True, stderr=True):
                        print(chunk.decode('utf-8', errors='replace') if isinstance(chunk, bytes)
                              else chunk, end='', flush=True)
                    result = container.wait()
                    if result['StatusCode'] != 0:
                        raise RuntimeError(f"Unit tests failed for {full_tag} (exit {result['StatusCode']}); "
                                           "see pytest output above")
                finally:
                    container.remove(force=True)

                print(f"[OK] Tests passed for image: {full_tag}")
            except ImageNotFound:
                print(f"[ERROR] Local image not found for testing: {full_tag}")
                raise
            except APIError as e:
                print(f"[ERROR] API error during testing for {full_tag}: {e}")
                raise
            except Exception as e:
                print(f"[ERROR] Unexpected error during testing for {full_tag}: {e}")
                raise


# ------------------------------------------------------------------------------
# Handlers for Each Mode
# ------------------------------------------------------------------------------
def handle_build(client, config, tag, root_dir):
    """Build all images in the configuration. Returns True only if every image built."""
    if not tag:
        print("[ERROR] --tag is required for building images.")
        return False
    if not (root_dir / "uv.lock").exists():
        print("[ERROR] Missing uv.lock. Run python3 scripts/lock_dependencies.py with index access first.")
        return False
    base_image_def = config["images"][0]
    dependent_images = config["images"][1:]

    print("[INFO] Building base image...")
    if not build_image(client, base_image_def, tag, root_dir):
        print("[ERROR] Base image build failed. Aborting.")
        return False

    print("[INFO] Building dependent images...")
    failed = []
    for img in dependent_images:
        if not build_image(client, img, tag, root_dir, base_image=base_image_def["name"]):
            failed.append(img["name"])

    if failed:
        print(f"[ERROR] Image build failed for: {', '.join(failed)}")
        return False
    return True


def handle_remove(client, config):
    """Remove all images listed in the configuration."""
    print("[INFO] Removing images...")
    for image_def in config["images"][::-1]:
        try:
            images = client.images.list(name=image_def["name"])
            for img in images:
                client.images.remove(image=img.id, force=True)
                print(f"[OK] Removed: {img.id}")
        except APIError as e:
            print(f"[ERROR] Failed to remove images: {e}")


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    args = parse_args()
    os.environ["VALIDATION_PROFILE"] = args.validation_profile
    config_file = Path(__file__).resolve().parent / "docker_config.json"
    config = load_config(config_file)
    root_dir = config_file.parent.parent
    client = docker.from_env()

    if args.mode == "build":
        if not handle_build(client, config, args.tag, root_dir):
            exit(1)
    elif args.mode == "remove":
        handle_remove(client, config)
    elif args.mode == "tag":
        tag_image(client, config, args.old_tag, args.new_tag)
    elif args.mode == "untag":
        untag_image(client, config, args.tag)
    elif args.mode == "push":
        push_images(client, config, args.tag, args.registry, timeout=args.push_timeout)
    elif args.mode == "test":
        test_images(client, config, args.tag)
    else:
        print("[ERROR] Unsupported mode.")


if __name__ == "__main__":
    main()
