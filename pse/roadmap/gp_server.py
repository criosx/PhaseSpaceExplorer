from flask import jsonify
from flask import Flask
from flask import abort, request
from pse.gp_server import GpServer
from pse.roadmap.broker_worker import PSEBrokerWorker, PSEPointService, ACQUISITION_FUNCTIONS
import sys

DEFAULT_PORT = 5025

class BrokerGpServer(GpServer):
    def __init__(self):
        super().__init__()
        self._broker = PSEBrokerWorker()
        self._broker._on_service_changed = self._sync_gpo
        self._broker.start()

    def add_routes(self):
        super().add_routes()
        self.app.add_url_rule("/get_info", view_func=self.get_info, methods=['GET'])

    def _sync_gpo(self, service):
        """Called by PSEBrokerWorker when a service is configured or cleared via broker."""
        self.gpo = service
        if service is not None:
            self.task_dict.update({'cancelled': False, 'progress': '0%', 'paused': False})
            self._set_paused(getattr(service, '_paused', False))
        else:
            self.task_dict['cancelled'] = True

    def _on_service_started(self, service):
        self._broker.set_service(service)

    def _on_service_stopped(self):
        self._broker.set_service(None)

    def _start_service(self, data):
        try:
            service = PSEPointService(**data)
            service.initialize()
        except ValueError as e:
            self.task_dict['cancelled'] = True
            self.task_dict['progress'] = '100%'
            return str(e)

        self.gpo = service
        self.task_dict['progress'] = '0%'
        self.task_dict['cancelled'] = False
        self.task_dict['paused'] = False
        self._on_service_started(service)
        return "PSE started"

    def check_post(self):
        # ROADMAP: validation is shared by start and resume. An existing service
        # is required for resume, so service eligibility must be checked separately.
        if request.method != 'POST':
            abort(400, description='Request method is not POST.')
        data = request.get_json()
        if data is None or not isinstance(data, dict):
            abort(400, description='No valid data received.')
        return data

    def start_pse(self):
        data = self.check_post()
        # ROADMAP: reject replacement of a running OR paused service only on start.
        if self.gpo is not None and not self.task_dict.get('cancelled', True):
            abort(400, description='Another PSE optimization is already running.')
        return self.pse_go(data, from_pause=False)

    def get_info(self):
        return jsonify({
            "has_service": self.gpo is not None,
            "status": self.get_status(),
            "storage_path": str(self.gpo.spath) if self.gpo else None,
            "acquisition_functions": list(ACQUISITION_FUNCTIONS.keys()),
        })

    def get_status(self):
        if self.gpo is not None:
            # ROADMAP: report pause independently of training status, which can
            # change as results from already dispatched trials are incorporated.
            if self.gpo._paused:
                return "paused"
            return self.gpo.task_dict.get('status', 'running')
        return "idle"

    def _set_paused(self, paused):
        # ROADMAP is a passive point service: this gates new broker requests,
        # without restarting Gp.run(), reinitializing hardware, or discarding data.
        # Keep both dictionaries consistent; results may still arrive while paused.
        self.gpo._paused = paused
        self.gpo.task_dict['paused'] = paused
        self.task_dict['paused'] = paused

    def pause_pse(self):
        if self.gpo is not None:
            self._set_paused(True)
        return "PSE paused"

    def pse_go(self, data, from_pause=False):
        data.pop('client', None)

        if from_pause:
            if self.gpo is not None:
                self._set_paused(False)
            return "PSE resumed"

        return self._start_service(data)

    def resume_pse(self):
        self.check_post()
        if self.gpo is not None and self.gpo._paused:
            self._set_paused(False)
            return "PSE resumed"
        return "PSE was not paused."

    def run(self, port=None):
        if port is None:
            port = DEFAULT_PORT
        self.port = port
        print(f"Starting Phase Space Explorer Flask server on port {self.port}")
        self.app.run(port=self.port)

    def stop_pse(self):
        if self.task_dict.get('cancelled', True):
            return "PSE was already stopped."
        self.task_dict['cancelled'] = True
        self._on_service_stopped()
        if self.gpo is not None:
            self.gpo.gp_hardware_shutdown()
            self.gpo = None
        return "PSE stopped"


# Backward-compatible alias
GpServer = BrokerGpServer

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else None
    BrokerGpServer().run(port)
    _ = input("Press enter to exit...")
