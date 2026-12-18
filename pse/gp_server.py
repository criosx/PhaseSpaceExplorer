from contextlib import closing
from flask import Flask, jsonify
from flask import abort, request
from pse.gp import Gp as GpObject
import socket
from threading import RLock, Thread
import sys

DEFAULT_PORT = 5025


class GpServer:
    def __init__(self):
        """
        Initialize shared optimizer control state, launch/stop guards, and HTTP routes.

        :return: no return value
        """
        self.gpo = None
        self.port = None
        self.p = None
        self._worker_lock = RLock()
        self._stopping = False
        self.task_dict = {
            'progress': "0%",
            'cancelled': True,
            'paused': False,
        }
        self.app = Flask(__name__)
        self.add_routes()

    def add_routes(self):
        """
        Register separate startup, pause, resume, execution, stop, and status endpoints.

        :return: no return value
        """
        self.app.add_url_rule("/", view_func=self.default, methods=['GET'])
        self.app.add_url_rule("/get_status", view_func=self.get_status, methods=['GET'])
        self.app.add_url_rule('/run_pse', view_func=self.run_pse, methods=['POST'])
        self.app.add_url_rule('/resume_pse', view_func=self.resume_pse, methods=['POST'])
        self.app.add_url_rule('/pause_pse', view_func=self.pause_pse, methods=['GET'])
        self.app.add_url_rule('/start_pse', view_func=self.start_pse, methods=['POST'])
        self.app.add_url_rule('/stop_pse', view_func=self.stop_pse, methods=['GET'])

    def check_post(self):
        """
        Validate a JSON request and reject launches during execution or stop cleanup.
        Callers hold the worker lock while checking eligibility and changing lifecycle state.

        :return: (dict) Validated request body after finished-worker cleanup.
        """
        if request.method != 'POST':
            abort(400, description='Request method is not POST.')
        data = request.get_json()
        if data is None or not isinstance(data, dict):
            abort(400, description='No valid data received.')
        if self._stopping:
            abort(409, description='PSE is stopping. Wait for Stop to finish before starting or resuming.')
        if self.p is not None and self.p.is_alive():
            abort(400, description='Another PSE optimization is already running.')
        if self.p is not None and not self.p.is_alive():
            # clean up finished threads
            self.p.join(timeout=0)
            self.p = None
        return data

    def default(self):
        return "Server is running on port {}".format(self.port)

    def get_status(self):
        """
        Report stop cleanup, worker activity, pause completion, or optimizer readiness.

        :return: (string) Current lifecycle status, including stopping, ready, paused, running, or idle.
        """
        if self._stopping:
            return 'stopping'
        status = self.task_dict.get('status', 'idle')
        if 'failure' in status:
            return status
        if self.gpo is None:
            return 'idle'
        if self.task_dict['paused'] and not self.task_dict['cancelled']:
            return 'pausing' if self.p is not None and self.p.is_alive() else 'paused'
        if self.p is not None and self.p.is_alive():
            return 'running'
        return status

    def pause_pse(self):
        """
        Pause dispatch and wait for the current loop while retaining the optimizer.
        Release the launch lock before waiting so stop can still cancel a draining loop.

        :return: (string or tuple) Pause result, inactive message, or HTTP 409 while Stop is pending.
        """
        with self._worker_lock:
            if self._stopping:
                return 'PSE is stopping.', 409
            if self.gpo is None or self.task_dict['cancelled']:
                return "PSE was not running."
            self.task_dict['paused'] = True
            worker = self.p
        if worker is not None:
            worker.join()
        with self._worker_lock:
            if self.p is worker:
                self.p = None
            if self.task_dict['paused'] and not self.task_dict['cancelled']:
                self.task_dict['status'] = 'paused'
        return "PSE paused"

    def resume_pse(self):
        """
        Unpause the retained optimizer without creating an execution worker.
        Call /run_pse separately to run the optimization loop. Configuration
        changes require stop and a new start with restart options.

        :return: (string or Flask response) Resume result or HTTP eligibility/configuration error.
        """
        with self._worker_lock:
            data = self.check_post()
            if data:
                abort(400, description='Resume accepts no configuration. Stop PSE before changing settings.')
            if self.task_dict['paused']:
                if self.task_dict['cancelled']:
                    return "PSE was canceled"
                if self.gpo is None:
                    abort(400, description='No paused optimizer is available to resume.')
                self.gpo.task_dict = self.task_dict
                try:
                    self.gpo.prepare_resume()
                except ValueError as error:
                    return str(error), 400
                return "PSE resumed"
            return "PSE was not paused."

    def run_pse(self):
        """
        Launch the loop on an existing initialized and unpaused optimizer.
        Never construct, reconfigure, or resume the retained object. A failed
        worker launch leaves it ready and unpaused so execution can be retried.

        :return: (string or Flask response) Loop-start result or HTTP eligibility/configuration error.
        """
        with self._worker_lock:
            data = self.check_post()
            if data:
                abort(400, description='Running the retained optimizer accepts no configuration.')
            if self.gpo is None or self.task_dict['cancelled']:
                abort(400, description='No active optimizer is available. Start PSE first.')
            if self.task_dict['paused']:
                abort(400, description='PSE is paused. Resume it before running the loop.')
            if not self.gpo._initialized:
                abort(400, description='The optimizer has not been initialized.')
            return self._launch_gp_thread()

    def run(self, port=None):
        if port is None:
            with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
                # Bind to a free port provided by the host.
                s.bind(('', 0))
                port = s.getsockname()[1]
        self.port = port
        print(f"Starting Phase Space Explorer Flask server on port {self.port}")
        self.app.run(port=self.port)

    def start_pse(self):
        """
        Construct a new optimizer and launch its initial loop with restart options.
        Paused, ready, or hardware-owning optimizers must be stopped before replacement.

        :return: (string or Flask response) Startup result or HTTP configuration/eligibility error.
        """
        with self._worker_lock:
            data = self.check_post()
            if 'resume' in data:
                abort(400, description='Use restart for file recovery; resume is reserved for unpausing.')
            if self.gpo is not None:
                if self.task_dict['paused']:
                    abort(400, description='PSE is paused. Resume or stop it before starting a new optimization.')
                if self.task_dict.get('status') == 'ready' or self.gpo._hardware_prepared:
                    abort(400, description='PSE is ready. Run or stop it before starting a new optimization.')
            self.task_dict['paused'] = False
            self.task_dict['cancelled'] = False
            return self.pse_go(data)

    def pse_go(self, data):
        """
        Dispatch fresh startup through the overridable optimizer-construction hook.
        :param data: (dict) Constructor settings, including optional restart policy and legacy client metadata.

        :return: (string or tuple) Startup result from start_gp_thread().
        """
        data.pop('client', None)
        return self.start_gp_thread(data, gpobject=GpObject)

    def start_gp_thread(self, data, gpobject=None):
        """
        Construct a new optimizer and start its worker without any resume behavior.
        Initial hardware/model preparation remains inside the execution worker.
        :param data: (dict) Constructor configuration, including restart and keep_in_flight.
        :param gpobject: (class or None, default None) Required Gp subclass to construct for startup.

        :return: (string or tuple) Startup message or error response with an HTTP status.
        """
        with self._worker_lock:
            if self._stopping:
                abort(409, description='PSE is stopping. Wait for Stop to finish before starting.')
            if self.p is not None and self.p.is_alive():
                abort(400, description='Another PSE optimization is already running.')
            try:
                self.gpo = gpobject(**data)
                self.gpo.task_dict = self.task_dict
            except ValueError as error:
                self.task_dict['cancelled'] = True
                self.task_dict['progress'] = '100%'
                return str(error), 400
            self.task_dict['progress'] = '0%'
            result = self._launch_gp_thread()
            return 'PSE started' if isinstance(result, str) else result

    def _launch_gp_thread(self):
        """
        Start one execution worker on the retained optimizer under the launch lock.
        Callers validate lifecycle eligibility. Concurrent starts cannot replace
        a live worker. Failure preserves pause/cancel flags and any ready state.

        :return: (string or tuple) Loop-start message or launch failure with HTTP 500.
        """
        with self._worker_lock:
            if self._stopping:
                abort(409, description='PSE is stopping. Wait for Stop to finish before running.')
            if self.p is not None and self.p.is_alive():
                abort(400, description='Another PSE optimization is already running.')
            self.gpo.task_dict = self.task_dict
            self.task_dict['status'] = 'running'
            try:
                self.p = Thread(target=self.gpo.run, args=(self.task_dict,))
                self.p.start()
            except RuntimeError as error:
                self.p = None
                self.task_dict['status'] = ('ready' if self.gpo._initialized
                                            else 'failure - could not start optimization loop')
                return str(error), 500
            return 'PSE loop started'

    def stop_pse(self):
        """
        Capture and stop the current optimizer without releasing a later replacement.
        Mark stopping under the launch lock, then join or shut down outside it.
        Reject new lifecycle work until cleanup finishes and clear only captured
        references. Repeated Stop requests do not duplicate cleanup. Failed cleanup
        retains references for a subsequent Stop attempt, including cancelled objects.

        :return: (string) Stop result or a message when already stopped or stopping.
                 Cleanup exceptions propagate as HTTP errors for request callers.
        """
        with self._worker_lock:
            if self._stopping:
                return 'PSE is already stopping.'
            if self.task_dict['cancelled'] and self.gpo is None and self.p is None:
                return 'PSE was already stopped.'
            optimizer, worker = self.gpo, self.p
            self._stopping = True
            self.task_dict['cancelled'] = True
            self.task_dict['status'] = 'stopping'
        try:
            if worker is not None:
                worker.join()
            elif optimizer is not None:
                if not optimizer.gp_hardware_shutdown():
                    raise RuntimeError('Could not shut down PSE hardware.')
                optimizer._hardware_prepared = False
            with self._worker_lock:
                if self.gpo is optimizer:
                    self.gpo = None
                if self.p is worker:
                    self.p = None
                if self.gpo is None and self.p is None:
                    self.task_dict['status'] = 'idle'
            return 'PSE stopped'
        except Exception:
            with self._worker_lock:
                if self.gpo is optimizer and self.p is worker:
                    self.task_dict['status'] = 'failure - could not stop PSE'
            raise
        finally:
            with self._worker_lock:
                self._stopping = False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m pse.gp_server <port>")
        sys.exit(1)

    port = int(sys.argv[1])
    gp_server = GpServer()
    gp_server.run(port)
    _ = input("Press enter to exit...")
