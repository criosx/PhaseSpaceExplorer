from contextlib import closing
from flask import Flask, jsonify
from flask import abort, request
from pse.gp import Gp as GpObject
import socket
from threading import Thread
import sys

DEFAULT_PORT = 5025


class GpServer:
    def __init__(self):
        self.gpo = None
        self.port = None
        self.p = None
        self.task_dict = {
            'progress': "0%",
            'cancelled': True,
            'paused': False,
        }
        self.app = Flask(__name__)
        self.add_routes()

    def add_routes(self):
        self.app.add_url_rule("/", view_func=self.default, methods=['GET'])
        self.app.add_url_rule("/get_status", view_func=self.get_status, methods=['GET'])
        self.app.add_url_rule('/resume_pse', view_func=self.resume_pse, methods=['POST'])
        self.app.add_url_rule('/pause_pse', view_func=self.pause_pse, methods=['GET'])
        self.app.add_url_rule('/start_pse', view_func=self.start_pse, methods=['POST'])
        self.app.add_url_rule('/stop_pse', view_func=self.stop_pse, methods=['GET'])

    def check_post(self):
        if request.method != 'POST':
            abort(400, description='Request method is not POST.')
        data = request.get_json()
        if data is None or not isinstance(data, dict):
            abort(400, description='No valid data received.')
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
        if "status" in self.task_dict:
            return self.task_dict["status"]
        else:
            return "no status to report"

    def pause_pse(self):
        # Pausing an idle/canceled server must not leave a flag that prevents
        # the next fresh run from performing any optimization.
        if self.gpo is None or self.task_dict['cancelled']:
            return "PSE was not running."
        self.task_dict['paused'] = True
        if self.p is not None:
            self.p.join()
            # keep the gpo alive
            # self.gpo = None
            self.p = None
        return "PSE paused"

    def resume_pse(self):
        data = self.check_post()
        if self.task_dict['paused']:
            self.task_dict['paused'] = False
            if not self.task_dict['cancelled']:
                # call start PSE function as functionally a restart from Pause is only different in that the hardware
                # is not being reinitialized, which will be decided based on inside gp.py the 'paused' flag in the
                # task_dict. Preserve initialization errors returned by the shared thread helper.
                return self.pse_go(data, from_pause=True)
            return "PSE was canceled"
        else:
            return "PSE was not paused."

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
        data = self.check_post()
        if self.gpo is not None and self.task_dict['paused']:
            abort(400, description='PSE is paused. Resume or stop it before starting a new optimization.')
        # Fresh runs must not inherit pause state from an idle or stopped run.
        self.task_dict['paused'] = False
        self.task_dict['cancelled'] = False
        return self.pse_go(data, from_pause=False)

    def pse_go(self, data, from_pause=False):
        if 'client' in data:
            if data['client'] == 'Test Ackley Function':
                # TODO: holdout from client support via this field. Remove in future iterations. Now the recommended
                #   way is subclassing
                pass
            del data['client']
        return self.start_gp_thread(data, from_pause=from_pause, gpobject=GpObject)

    def start_gp_thread(self, data, from_pause=False, gpobject=None):
        try:
            if from_pause:
                # just reinitialize the object with updated arguments, keep inits from children untouched
                GpObject.__init__(self.gpo, **data)
            else:
                self.gpo = gpobject(**data)
        except ValueError as e:
            self.task_dict['cancelled'] = True
            self.task_dict['progress'] = '100%'
            return str(e)

        self.task_dict["progress"] = "0%"
        self.p = Thread(target=self.gpo.run, args=(self.task_dict, from_pause))
        self.p.start()

        return "PSE started"

    def stop_pse(self):
        if self.task_dict['cancelled']:
            return "PSE was already stopped."
        self.task_dict["cancelled"] = True
        if self.p is not None:
            self.p.join()
            self.gpo = None
            self.p = None
        else:
            # PSE not cancelled, but process not alive -> gp is in pause
            # shut down hardware
            if self.gpo is not None:
                self.gpo.gp_hardware_shutdown()
                self.gpo = None
        return "PSE stopped"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m pse.gp_server <port>")
        sys.exit(1)

    port = int(sys.argv[1])
    gp_server = GpServer()
    gp_server.run(port)
    _ = input("Press enter to exit...")
