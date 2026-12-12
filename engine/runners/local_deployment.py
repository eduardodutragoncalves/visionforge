"""Serve the generated inference API and demo for one deployment package."""

import os
import sys
from pathlib import Path
from threading import Thread


def exit_when_engine_closes():
    # The engine owns the other end of stdin, even if it is killed or reloaded.
    sys.stdin.buffer.read(1)
    os._exit(0)


def main():
    Thread(target=exit_when_engine_closes, daemon=True).start()
    package_dir, dependency_dir = sys.argv[1:]
    if dependency_dir:
        sys.path.insert(0, dependency_dir)

    from werkzeug.serving import make_server

    runner_dir = Path(__file__).resolve().parent
    sys.path[:0] = [str(runner_dir), str(runner_dir.parents[1])]
    from deployment_demo import DemoRuntimes, RulesStore, create_demo_app, create_inference_app
    from engine.services.deployment_metadata import load_deployment_model

    sys.path.insert(0, package_dir)
    import inference_server

    package = Path(package_dir)
    model_task = inference_server.MODEL_TASK
    inference_server.get_runtime()
    rules_store = RulesStore(package, inference_server.get_runtime)

    def make_runtimes():
        return DemoRuntimes(
            package, model_task, inference_server.DEFAULT_BACKEND_ORDER,
            inference_server.get_runtime, inference_server.SELECTED_BACKEND,
        )

    api_app = create_inference_app(package, make_runtimes, inference_server.get_runtime, model_task, rules_store=rules_store)
    api = make_server("127.0.0.1", 0, api_app, threaded=True)
    api_url = f"http://127.0.0.1:{api.server_port}"
    # A local package lives under <variant>/deploy/<target>/<package>.
    model_details = load_deployment_model(package.parents[2])
    demo_app = create_demo_app(package, make_runtimes, api_url=api_url,
                               model_task=model_task, model_details=model_details, rules_store=rules_store)
    demo = make_server("127.0.0.1", 0, demo_app, threaded=True)
    Thread(target=api.serve_forever, daemon=True).start()
    print(f"VF_LOCAL_READY {api.server_port} {demo.server_port}", flush=True)
    demo.serve_forever()


if __name__ == "__main__":
    main()
