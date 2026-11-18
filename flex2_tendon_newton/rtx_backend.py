"""Use system OVLibraries through Newton's native OVStage / OVRTX viewer."""
import importlib
import importlib.util
import os
from pathlib import Path
import sys


def load_libraries():
    # Load only the two system packages; adding the entire system site directory
    # would accidentally replace Newton's Warp 1.19 with the system Warp 1.18.
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    root = Path(os.environ.get("OVLIBRARIES_PATH", f"/usr/local/lib/{version}/dist-packages"))
    if all((root / name / "__init__.py").is_file() for name in ("ovstage", "ovrtx")):
        for name in ("ovstage", "ovrtx"):
            if name in sys.modules:
                existing = Path(sys.modules[name].__file__).resolve()
                if existing != (root / name / "__init__.py").resolve():
                    raise RuntimeError(f"{name} already loaded from {existing}; start a fresh Python process")
                continue
            spec = importlib.util.spec_from_file_location(name, root / name / "__init__.py",
                                                        submodule_search_locations=[str(root / name)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(name, None)
                raise
    modules = [importlib.import_module(name) for name in ("ovstage", "ovrtx")]
    return {name: {"version": module.__version__, "path": module.__file__}
            for name, module in zip(("ovstage", "ovrtx"), modules)}


def create_viewer(args):
    root = Path(__file__).resolve().parent
    os.environ.setdefault("XDG_CACHE_HOME", str(root / ".runtime/xdg_cache"))
    info = load_libraries()
    import newton
    import numpy as np
    import ovstage
    import warp

    class SystemOVLibrariesViewer(newton.viewer.ViewerRTX):
        # Newton's pinned OVStage 0.3 allowed integer tokens; system 0.4 uses
        # typed handles. Extract raw_id only at the numeric tensor boundary.
        def _write_runtime_attribute(self, prim_paths, attribute_name, values, *,
                                     is_array=False, is_matrix=False, cuda_stream=None):
            if isinstance(values, (list, tuple)) and values and isinstance(values[0], str):
                if self._ovstage is None or self._ovstage_paths is None:
                    return
                tokens = [self._ovstage_paths.intern_token(value) for value in values]
                tensor = np.asarray([getattr(token, "raw_id", token) for token in tokens], dtype=np.uint64)
                self._ovstage.write_attribute(
                    self._get_ovstage_query(prim_paths), attribute_name,
                    ordinal=self._ovstage_ordinal, tensors=tensor, is_array=is_array,
                    semantic=ovstage.AttributeSemantic.TOKEN_ID, cuda_stream=cuda_stream).wait()
                return
            super()._write_runtime_attribute(prim_paths, attribute_name, values,
                is_array=is_array, is_matrix=is_matrix, cuda_stream=cuda_stream)

    print(f"OVLibraries: OVRTX {info['ovrtx']['version']}, OVStage {info['ovstage']['version']}; "
          "initializing RTX (the first shader compilation can take a few minutes).", flush=True)
    viewer = SystemOVLibrariesViewer(
        width=args.width, height=args.height, headless=not args.viewer, fps=args.fps,
        environment=args.rtx_environment, async_rendering=False,
        render_settings={"omni:rtx:dlss:frameGeneration": ("bool", False)},
    )
    info.update(renderer="OVRTX", scene="OVStage", viewer="Newton ViewerRTX",
                warp_version=warp.__version__, warp_path=warp.__file__,
                async_rendering=False, environment=args.rtx_environment,
                resolution=[args.width, args.height])
    return viewer, info
