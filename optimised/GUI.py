"""
GUI.py (optimised)

Same live-scoring app as the repo root's GUI.py, but wired to the ONNX
video_processing.py in this folder instead of the ultralytics/torch one, so
it runs on the lightweight optimised/requirements.txt stack (no torch).

One behavioural difference from the root version is in _render: since
video_processing.py here crops each frame to a square *before* running the
model, `result.boxes.xywh` already comes back in that crop's pixel space, so
unlike the root version we don't subtract crop_start again when placing the
"Live" debug boxes.

The other difference is concurrency: video capture, inference, scoring and
text-to-speech all run on background threads (video_processing.VideoProcessing
and speaker.Speaker), never on the Tk thread. This GUI only ever touches Tk
widgets/the canvas, polling the worker's latest published snapshot via
root.after(...) in _poll_worker, and sends corrections (drag/add/delete a
dart or calibration marker, commit score) to the worker through a command
queue instead of mutating its state directly.
"""

from video_processing import VideoProcessing, MoveCalibration, DeleteCalibration, MoveDart, AddDart, DeleteDart, CommitScoreNow
from game_logic import GameLogic
from get_scores import GetScores
from speaker import Speaker

import argparse
import cv2
import numpy as np
import os
import threading
import traceback

from tkinter import *
from tkinter import font  # submodule for dealing with fonts
from tkinter import ttk  # submodule implementing a set of newer 'themed' widgets
from PIL import ImageTk, Image

POLL_INTERVAL_MS = 80  # how often the Tk thread polls the worker's latest snapshot (~12Hz)
STATUS_TEXT = {
    'connecting': 'Connecting...',
    'waiting_calibration': 'Waiting for calibration...',
    'scoring': '',
    'speaking': 'Speaking...',
    'game_over': 'Game over',
}

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, 'models', 'dart_yolo_800_fp16.onnx')


def _parse_crop_region(s):
    parts = s.split(',')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('expected "x0,y0,size", e.g. "120,0,960"')
    try:
        x0, y0, size = (int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError('expected "x0,y0,size", e.g. "120,0,960"')
    return x0, y0, size


def parse_args():
    parser = argparse.ArgumentParser(description="Dart Sense (optimised, ONNX) live-scoring GUI")

    # menu-screen settings - these just pre-fill the menu fields, which
    # remain editable before the game starts
    parser.add_argument('--game-type', default='x01', choices=['x01', '121', 'cricket'], help='game type (default: %(default)s)')
    parser.add_argument('--legs', type=int, default=3, help='legs, first to (default: %(default)s)')
    parser.add_argument('--starting-score', type=int, default=501, help='x01 starting score (default: %(default)s)')
    parser.add_argument('--players', type=int, default=1, help='number of players (default: %(default)s)')
    parser.add_argument('--player-names', nargs='*', default=None, metavar='NAME', help='player names, space separated (default: "Player 1", "Player 2", ...)')
    parser.add_argument('--call-scores', action=argparse.BooleanOptionalAction, default=True, help='speak scores out loud (default: %(default)s)')
    parser.add_argument('--ip', default='192.168.0.56:8080', help='webcam IP:port, e.g. from the IP Webcam app (default: %(default)s)')
    parser.add_argument('--demo-mode', action=argparse.BooleanOptionalAction, default=False, help='demo mode: smaller canvas, no debug controls (default: %(default)s)')
    parser.add_argument('--calibration-conf', type=float, default=None, help='minimum confidence to trust a calibration marker; live feeds often need this lower than the 0.85 default, try 0.6-0.7 (default: GetScores default / DART_CALIBRATION_CONF env var)')
    parser.add_argument('--max-fps', type=float, default=0, help='cap how fast frames are pulled from the webcam, 0 = unlimited (default: %(default)s)')
    parser.add_argument('--crop-region', type=_parse_crop_region, default=None, metavar='X0,Y0,SIZE', help='pixel region of the source frame to crop and feed to the model, as "x0,y0,size" (default: centre square crop; can also be set from the GUI\'s "Select..." button)')

    # model settings - not shown in the menu, only available via CLI
    parser.add_argument('--weights', default=DEFAULT_WEIGHTS, help='path to the ONNX model (default: %(default)s)')
    parser.add_argument('--imgsz', type=int, default=800, help='model input size the weights were exported for (default: %(default)s)')
    parser.add_argument('--conf', type=float, default=0.5, help='detection confidence threshold for the initial NMS filtering (default: %(default)s)')
    parser.add_argument('--motion-threshold', type=float, default=0, help='skip re-running the model when consecutive frames are nearly identical (mean grayscale pixel diff on a 48x48 downsample, below this = unchanged); the model forward pass dominates CPU cost, and the board is static most of the time between throws. 0 disables this and always runs inference (default: %(default)s)')
    parser.add_argument('--motion-heartbeat', type=float, default=2.0, help='force a real inference at least this often in seconds, regardless of motion, to bound staleness and periodically re-verify calibration (default: %(default)s)')

    return parser.parse_args()


class ToolTip:
    """Small hover tooltip, since ttk has no built-in one."""

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tipwindow = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, event=None):
        if self.tipwindow or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
        self.tipwindow = tw = Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        Label(tw, text=self.text, justify=LEFT, background="#ffffe0",
              relief=SOLID, borderwidth=1, font=("Helvetica", 9)).pack(ipadx=4, ipady=2)

    def hide(self, event=None):
        if self.tipwindow:
            self.tipwindow.destroy()
            self.tipwindow = None


class GUI:
    def __init__(self, args=None):
        self.args = args or parse_args()
        self.video_processing = VideoProcessing(self.args.weights, imgsz=self.args.imgsz, conf=self.args.conf, calibration_conf=self.args.calibration_conf, max_fps=self.args.max_fps, motion_threshold=self.args.motion_threshold, motion_heartbeat=self.args.motion_heartbeat)
        self.predict = GetScores()

        self.root = Tk()
        self.root.title("Dart Sense")
        self.root.columnconfigure(0, weight=1)  # columns and rows are resized to fill window
        self.root.rowconfigure(0, weight=1)
        self.root.protocol("WM_DELETE_WINDOW", self._shutdown)

        self.crop_rect = self.args.crop_region  # (x0, y0, size) in source-frame pixels; None = centre square crop
        self.speaker = None
        self._poll_job = None

    def launch(self):
        self.menu_frame = ttk.Frame(self.root, padding="3 3 12 12")
        self.menu_frame.grid(column=0, row=0, sticky=(N, W, E, S))

        # add widgets for selecting game type
        ttk.Label(self.menu_frame, text="Game type:").grid(column=1, row=2, sticky=W)
        self.game_type = StringVar(self.menu_frame, self.args.game_type)
        game_type_combobox = ttk.Combobox(self.menu_frame, textvariable=self.game_type, values=["x01", "121", "cricket"])
        game_type_combobox.grid(column=2, row=2, sticky=(W, E))

        ttk.Label(self.menu_frame, text="Legs (first to):").grid(column=1, row=3, sticky=W)
        self.legs = IntVar(self.menu_frame, self.args.legs)
        legs_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.legs)
        legs_entry.grid(column=2, row=3, sticky=(W, E))

        # if x01, add widget to allow user to enter starting score
        self.starting_score = IntVar(self.menu_frame, self.args.starting_score)
        ttk.Label(self.menu_frame, text="Starting score:").grid(column=1, row=4, sticky=W)
        starting_score_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.starting_score)
        starting_score_entry.grid(column=2, row=4, sticky=(W, E))

        # add widgets for selecting number of players
        ttk.Label(self.menu_frame, text="Players:").grid(column=1, row=1, sticky=W)
        self.num_players = IntVar(self.menu_frame, self.args.players)
        num_players_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.num_players)
        num_players_entry.grid(column=2, row=1, sticky=(W, E))

        # add tickbox for calling out scores
        ttk.Label(self.menu_frame, text="Call scores:").grid(column=1, row=5, sticky=W)
        self.call_scores = BooleanVar(self.menu_frame, self.args.call_scores)
        call_scores_checkbutton = ttk.Checkbutton(self.menu_frame, variable=self.call_scores)
        call_scores_checkbutton.grid(column=2, row=5, sticky=W)

        # create widget for ip webcam source
        ttk.Label(self.menu_frame, text="Webcam IP:").grid(column=1, row=6, sticky=W)
        self.ip = StringVar(self.menu_frame, self.args.ip)
        ip_entry = ttk.Entry(self.menu_frame, width=15, textvariable=self.ip)
        ip_entry.grid(column=2, row=6, sticky=(W, E))

        # tick button for demo mode
        ttk.Label(self.menu_frame, text="Demo mode:").grid(column=1, row=7, sticky=W)
        self.demo_mode = BooleanVar(self.menu_frame, self.args.demo_mode)
        demo_mode_checkbutton = ttk.Checkbutton(self.menu_frame, variable=self.demo_mode)
        demo_mode_checkbutton.grid(column=2, row=7, sticky=W)

        # calibration marker confidence threshold - live camera feeds tend to
        # score lower than the clean training images, so this is tunable
        # here rather than requiring a code edit (see get_scores.py)
        ttk.Label(self.menu_frame, text="Calibration confidence:").grid(column=1, row=8, sticky=W)
        self.calibration_conf = DoubleVar(self.menu_frame, self.video_processing.predict.calibration_conf)
        calibration_conf_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.calibration_conf)
        calibration_conf_entry.grid(column=2, row=8, sticky=(W, E))
        ToolTip(calibration_conf_entry, "Minimum detection confidence (0-1) required to trust a\n"
                                         "calibration marker. Live camera feeds tend to score lower\n"
                                         "than the training images - if the canvas stays blank once\n"
                                         "the game starts, try lowering this (e.g. 0.6-0.7).")

        # cap on how fast frames are pulled from the webcam
        ttk.Label(self.menu_frame, text="Max FPS:").grid(column=1, row=9, sticky=W)
        self.max_fps = DoubleVar(self.menu_frame, self.video_processing.max_fps or 0)
        max_fps_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.max_fps)
        max_fps_entry.grid(column=2, row=9, sticky=(W, E))
        ToolTip(max_fps_entry, "Maximum rate to pull frames from the webcam. 0 = unlimited\n"
                                "(as fast as the source provides them and inference allows).\n"
                                "Lower this to reduce CPU/network load if scoring doesn't\n"
                                "need every frame.")

        # let the user pick which part of the webcam frame gets cropped and
        # fed to the model, instead of always the centre square
        ttk.Label(self.menu_frame, text="Crop area:").grid(column=1, row=10, sticky=W)
        self.crop_status = StringVar(self.menu_frame, "Centre (default)" if self.crop_rect is None else f"Custom ({self.crop_rect[0]}, {self.crop_rect[1]}, {self.crop_rect[2]}px)")
        crop_status_label = ttk.Label(self.menu_frame, textvariable=self.crop_status)
        crop_status_label.grid(column=2, row=10, sticky=(W, E))
        self.crop_select_button = ttk.Button(self.menu_frame, text="Select...", command=self._select_crop_area)
        self.crop_select_button.grid(column=3, row=10, sticky=W)
        ToolTip(self.crop_select_button, "Grab a frame from the webcam and drag out the square\n"
                                     "region to crop and feed to the model. Defaults to a\n"
                                     "centre square crop of the frame if left unset.")

        # skip re-running the model on frames that look the same as the last
        # one it actually ran on - the model forward pass dominates CPU cost,
        # and the board is static most of the time between throws
        ttk.Label(self.menu_frame, text="Motion threshold:").grid(column=1, row=11, sticky=W)
        self.motion_threshold = DoubleVar(self.menu_frame, self.video_processing.motion_threshold or 0)
        motion_threshold_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.motion_threshold)
        motion_threshold_entry.grid(column=2, row=11, sticky=(W, E))
        ToolTip(motion_threshold_entry, "Skip re-running the model when consecutive frames look\n"
                                         "the same (mean grayscale pixel diff below this on a\n"
                                         "48x48 downsample). Lower = more sensitive to small\n"
                                         "changes. 0 disables this and always runs inference.")

        ttk.Label(self.menu_frame, text="Motion heartbeat (s):").grid(column=1, row=12, sticky=W)
        self.motion_heartbeat = DoubleVar(self.menu_frame, self.video_processing.motion_heartbeat or 0)
        motion_heartbeat_entry = ttk.Entry(self.menu_frame, width=7, textvariable=self.motion_heartbeat)
        motion_heartbeat_entry.grid(column=2, row=12, sticky=(W, E))
        ToolTip(motion_heartbeat_entry, "Force a real inference at least this often (seconds),\n"
                                         "regardless of motion, to bound staleness and keep\n"
                                         "re-verifying calibration even on a static scene.")

        def _start_game():
            self.video_processing.predict.calibration_conf = self.calibration_conf.get()
            self.video_processing.max_fps = self.max_fps.get()
            self.video_processing.crop_rect = self.crop_rect
            self.video_processing.motion_threshold = self.motion_threshold.get()
            self.video_processing.motion_heartbeat = self.motion_heartbeat.get()
            self.speaker = Speaker() if self.call_scores.get() else None
            self.scorer = GameLogic(self.game_type.get(), [player.get() for player in self.player_names], self.starting_score.get(), self.legs.get(), self.call_scores.get(), speak=self.speaker.say if self.speaker else None)
            self._game_screen()
            self._last_rendered_frame_id = -1
            self._poll_job = None
            self.video_processing.start(self.ip.get(), self.scorer, speaker=self.speaker)
            self._poll_worker()

        # use number of players to create entry boxes for player names
        def update_player_names():
            self.menu_frame.destroy()
            self.player_frame = ttk.Frame(self.root, padding="3 3 12 12")
            self.player_frame.grid(column=0, row=0, sticky=(N, W, E, S))
            # add a back button which runs the launch method
            back_button = ttk.Button(self.player_frame, text="Back", command=self.launch)
            back_button.grid(column=1, row=1, sticky=W)
            ttk.Label(self.player_frame, text="Player names:").grid(column=1, row=2, sticky=W)
            self.player_names = []
            names = self.args.player_names or []
            for i in range(1, self.num_players.get() + 1):
                default_name = names[i - 1] if i - 1 < len(names) else f'Player {i}'
                player_name = StringVar(self.player_frame, default_name)
                player_entry = ttk.Entry(self.player_frame, width=7, textvariable=player_name)
                player_entry.grid(column=2, row=i + 1, sticky=(W, E))
                self.player_names.append(player_name)
            # destroy button
            add_player_names_button.destroy()
            # create button to start game
            start_game_button = ttk.Button(self.player_frame, text="Start", command=_start_game)
            start_game_button.grid(column=2, row=2 + self.num_players.get(), sticky=W, columnspan=2)
            self.root.bind("<Return>", lambda e: _start_game())

        # create button to allow user to add player names
        add_player_names_button = ttk.Button(self.menu_frame, text="Next", command=update_player_names)
        add_player_names_button.grid(column=2, row=13, sticky=W, columnspan=2)
        self.root.bind("<Return>", lambda e: add_player_names_button.invoke())
        self.root.mainloop()

        # mainloop() only returns once the window is already gone (root.quit()
        # was called by _shutdown/_show_game_over, which only *signal* the
        # worker/speaker to stop so the Tk thread is never blocked while the
        # window is visible). Block briefly here - invisible to the user - to
        # actually join those daemon threads before the process exits: killing
        # a daemon thread mid native call (e.g. onnxruntime's session.run(),
        # cv2's cap.read()) during Python's own interpreter shutdown reliably
        # aborts/segfaults the whole process, independent of Tk entirely -
        # confirmed by reproducing it with request_stop()+immediate exit and
        # no Tk involved at all, and confirming stop()'s join eliminates it.
        self.video_processing.stop()
        if self.speaker is not None:
            self.speaker.stop()

    def _select_crop_area(self):
        """Grab a single frame from the configured webcam source and let the
        user drag out a square region on it, to use as the model's crop
        instead of the default centre square. The grab itself blocks (the
        webcam may be slow to connect), so it runs on a background thread -
        this handler only kicks that off and returns immediately."""
        self.crop_select_button.state(['disabled'])
        self.crop_status.set("Connecting...")
        source = self.ip.get()
        threading.Thread(target=self._grab_crop_frame, args=(source,), daemon=True).start()

    def _grab_crop_frame(self, source):
        cap = cv2.VideoCapture(0 if source == 'webcam' else f'http://{source}/video')
        ret, frame = cap.read()
        cap.release()
        self.root.after(0, lambda: self._on_crop_frame_grabbed(ret, frame))

    def _on_crop_frame_grabbed(self, ret, frame):
        self.crop_select_button.state(['!disabled'])
        if not ret:
            self.crop_status.set("Couldn't grab a frame - check the webcam IP")
            return

        h, w = frame.shape[:2]
        scale = min(700 / w, 700 / h, 1.0)
        disp_w, disp_h = int(w * scale), int(h * scale)
        disp_frame = cv2.resize(frame, (disp_w, disp_h))

        top = Toplevel(self.root)
        top.title("Select crop area")

        ttk.Label(top, text="Drag to draw a square, then Confirm (Enter). Esc cancels.").grid(column=0, row=0, columnspan=3, sticky=W)

        canvas = Canvas(top, width=disp_w, height=disp_h)
        canvas.grid(column=0, row=1, columnspan=3)
        photo = ImageTk.PhotoImage(image=Image.fromarray(disp_frame[:, :, ::-1]))
        canvas.image = photo  # keep a reference, else tkinter garbage-collects it
        canvas.create_image(0, 0, image=photo, anchor=NW)

        selection = {'start': None, 'end': None, 'rect': None}

        def on_press(event):
            selection['start'] = (max(0, min(disp_w, event.x)), max(0, min(disp_h, event.y)))
            selection['end'] = None
            if selection['rect'] is not None:
                canvas.delete(selection['rect'])
                selection['rect'] = None

        def on_drag(event):
            if selection['start'] is None:
                return
            x0, y0 = selection['start']
            dx, dy = event.x - x0, event.y - y0
            side = max(abs(dx), abs(dy))  # keep the drag square
            x1 = max(0, min(disp_w, x0 + (side if dx >= 0 else -side)))
            y1 = max(0, min(disp_h, y0 + (side if dy >= 0 else -side)))
            selection['end'] = (x1, y1)
            if selection['rect'] is not None:
                canvas.delete(selection['rect'])
            selection['rect'] = canvas.create_rectangle(x0, y0, x1, y1, outline='red', width=2)

        def confirm(event=None):
            if selection['start'] is not None and selection['end'] is not None:
                x0, y0 = selection['start']
                x1, y1 = selection['end']
                left, right = sorted((x0, x1))
                top_, bottom = sorted((y0, y1))
                size_disp = min(right - left, bottom - top_)
                if size_disp >= 10:  # ignore accidental clicks/tiny drags
                    self.crop_rect = (int(left / scale), int(top_ / scale), int(size_disp / scale))
                    self.crop_status.set(f"Custom ({self.crop_rect[0]}, {self.crop_rect[1]}, {self.crop_rect[2]}px)")
            top.destroy()

        def reset_to_centre():
            self.crop_rect = None
            self.crop_status.set("Centre (default)")
            top.destroy()

        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)

        button_frame = ttk.Frame(top)
        button_frame.grid(column=0, row=2, columnspan=3, sticky=W)
        ttk.Button(button_frame, text="Confirm", command=confirm).grid(column=0, row=0)
        ttk.Button(button_frame, text="Reset to centre", command=reset_to_centre).grid(column=1, row=0)
        ttk.Button(button_frame, text="Cancel", command=top.destroy).grid(column=2, row=0)

        top.bind("<Return>", confirm)
        top.bind("<Escape>", lambda e: top.destroy())

    def _poll_worker(self):
        """Runs on the Tk thread via root.after - the only place that reads
        the worker's latest snapshot and touches the canvas/status label.
        Never calls into inference/scoring code directly."""
        snap = self.video_processing.snapshot_box.read()

        if snap is not None and snap.frame_id != self._last_rendered_frame_id:
            try:
                self._render(snap)
            except Exception:
                # a bad frame (e.g. a transient degenerate homography) must not
                # permanently freeze the canvas - log it and keep polling so the
                # next snapshot gets a fresh chance to render
                traceback.print_exc()
            self._last_rendered_frame_id = snap.frame_id

        if snap is not None:
            self.status_label.configure(text=STATUS_TEXT.get(snap.status, ''))

        if snap is not None and snap.game_over:
            self._show_game_over()
            return

        self._poll_job = self.root.after(POLL_INTERVAL_MS, self._poll_worker)

    def _show_game_over(self):
        # request_stop() only (not stop()): both threads are already
        # exiting/idle by the time game_over is set, and this runs on the Tk
        # thread, which must never block on a thread join
        self.status_label.configure(text=STATUS_TEXT['game_over'])
        self.video_processing.request_stop()
        if self.speaker is not None:
            self.speaker.request_stop()

    def _shutdown(self):
        # signal-only, non-blocking: this runs on the Tk thread (Escape /
        # window close), which must never block on a background thread join.
        # Both threads are daemons, so they'll finish cleaning up (releasing
        # the camera, finishing/dropping queued speech) on their own even
        # after the process starts exiting.
        if self._poll_job is not None:
            self.root.after_cancel(self._poll_job)
            self._poll_job = None
        if hasattr(self, 'video_processing'):
            self.video_processing.request_stop()
        if getattr(self, 'speaker', None) is not None:
            self.speaker.request_stop()
        self.root.quit()

    def _game_screen(self):
        self.player_frame.destroy()
        self.H_matrix = None  # no homography yet - set once calibration first succeeds

        if self.demo_mode.get():
            self.display_size = 500
        else:
            self.display_size = 720

        self.mainframe = ttk.Frame(self.root, padding="3 3 12 12")  # encompasses all parts of the UI
        self.mainframe.grid(column=0, row=0, sticky=(N, W, E, S))

        self.canvas = Canvas(self.mainframe, width=self.display_size, height=self.display_size)
        self.canvas.grid(column=1, row=self.scorer.num_players + 5, columnspan=8, rowspan=8)

        self.heading_font = font.Font(family='Helvetica', size=13, underline=True)
        self.current_player_font = font.Font(family='Helvetica', size=13, weight='bold')
        self.text_font = font.Font(family='Helvetica', size=13)

        # change style for buttons to use Helvetica font
        s = ttk.Style()
        s.configure('TButton', font=('Helvetica', 9))
        s.configure('TCheckbutton', font=('Helvetica', 9))
        s.configure('TRadiobutton', font=('Helvetica', 9))
        s.configure('TLabel', font=('Helvetica', 9))

        # scorecard
        ttk.Label(self.mainframe, text=f'Race to {self.scorer.num_legs}', font=self.heading_font).grid(column=1, row=1, sticky=W)
        ttk.Label(self.mainframe, text="Legs", font=self.heading_font).grid(column=2, row=1, sticky=W)
        ttk.Label(self.mainframe, text="Scores", font=self.heading_font).grid(column=3, row=1, sticky=W)
        ttk.Label(self.mainframe, text="Avg", font=self.heading_font).grid(column=4, row=1, sticky=W)
        ttk.Label(self.mainframe, text="Visit", font=self.heading_font).grid(column=5, row=1, sticky=W, padx=(0, 120))

        # instantiate labels for each player, which will be updated later
        self.player_name_labels = []
        self.leg_labels = []
        self.score_labels = []
        self.avg_labels = []
        for i in range(self.scorer.num_players):
            name_label = ttk.Label(self.mainframe, text=self.scorer.player_names[i])  # assigning text as it won't change
            leg_label, score_label, avg_label = ttk.Label(self.mainframe), ttk.Label(self.mainframe), ttk.Label(self.mainframe)
            name_label.grid(column=1, row=i + 2, sticky=W); leg_label.grid(column=2, row=i + 2, sticky=W); score_label.grid(column=3, row=i + 2, sticky=W); avg_label.grid(column=4, row=i + 2, sticky=W)

            self.player_name_labels.append(name_label); self.leg_labels.append(leg_label); self.score_labels.append(score_label); self.avg_labels.append(avg_label)

        # current visit display
        if self.demo_mode.get():
            self.dart_colours = ['cyan'] * 3
        else:
            self.dart_colours = ['cyan', 'yellow', 'deep pink']
        self.graphics_font = font.Font(family='Helvetica', size=10, weight='bold')

        self.visit_label = ttk.Label(self.mainframe, font=self.current_player_font)
        self.visit_label.grid(column=5, row=2, sticky=W)

        # shows what the scoring/TTS worker threads are currently doing, so
        # the user always has visibility into background work
        self.status_label = ttk.Label(self.mainframe)
        self.status_label.grid(column=5, row=3, sticky=W)

        self.display_type = StringVar(self.mainframe, value='imageplane')

        self.display_predictions = BooleanVar(self.mainframe, True)
        self.display_labels = BooleanVar(self.mainframe, False)

        if not self.demo_mode.get():
            # radio buttons for display transformed, regular and live
            ttk.Label(self.mainframe, text="Display:", underline=0).grid(column=7, row=1, sticky=W)
            original_button = ttk.Radiobutton(self.mainframe, text='Original', variable=self.display_type, value='imageplane')
            transform_button = ttk.Radiobutton(self.mainframe, text='Transformed', variable=self.display_type, value='boardplane')
            live_button = ttk.Radiobutton(self.mainframe, text='Live', variable=self.display_type, value='live')

            original_button.grid(column=7, row=2, sticky=W)
            transform_button.grid(column=7, row=3, sticky=W)
            live_button.grid(column=7, row=4, sticky=W)
            ToolTip(original_button, "Show the raw camera view (shortcut: d cycles views)")
            ToolTip(transform_button, "Show the board warped to a flat, top-down view")
            ToolTip(live_button, "Show raw model detections and confidence scores, for debugging")

            self.fps_label = ttk.Label(self.mainframe)
            self.fps_label.grid(column=7, row=self.scorer.num_players + 4, sticky=W)

            prediction_button = ttk.Checkbutton(self.mainframe, text="Predictions", variable=self.display_predictions, underline=0)
            prediction_button.grid(column=1, row=self.scorer.num_players + 4, columnspan=2, sticky=W)
            ToolTip(prediction_button, "Toggle the dart/calibration marker overlay circles (shortcut: p)")

            labels_button = ttk.Checkbutton(self.mainframe, text="Labels", underline=0, variable=self.display_labels)
            labels_button.grid(column=2, row=self.scorer.num_players + 4, columnspan=2, sticky=W)
            ToolTip(labels_button, "Toggle score/confidence text labels next to each marker (shortcut: l)")

        # add button for allowing user to add a dart that hasn't been detected
        add_button = ttk.Button(self.mainframe, text="Add dart", underline=0, command=self._add_dart)
        add_button.grid(column=6, row=1, sticky=W)
        ToolTip(add_button, "Manually add a dart that wasn't detected automatically,\n"
                             "at the board centre - then drag it into place (shortcut: a)")

        # add button for committing score, in event of bounce-outs
        commit_button = ttk.Button(self.mainframe, text="Commit score", underline=0, command=lambda: self.video_processing.command_queue.put(CommitScoreNow()))
        commit_button.grid(column=6, row=2, sticky=W)
        ToolTip(commit_button, "Score the current visit now, even with fewer than 3 darts.\n"
                                "Use this for bounce-outs, where a dart won't be detected\n"
                                "because it fell off the board (shortcut: Enter)")

        # button for saving image and labels in YOLO format
        self.save_button = ttk.Button(self.mainframe, text="Save data", underline=0, command=self.save_data)
        self.save_button.grid(column=6, row=3, sticky=W)
        ToolTip(self.save_button, "Save this frame and its detected dart/calibration positions\n"
                              "as YOLO-format training data, in data/images and data/labels\n"
                              "(shortcut: s)")
        # assign key bindings for buttons
        self.root.bind('<Escape>', lambda e: self._shutdown())
        self.root.bind('d', lambda e: transform_button.invoke() if self.display_type.get() == 'imageplane' else original_button.invoke() if self.display_type.get() == 'live' else live_button.invoke())
        self.root.bind('p', lambda e: prediction_button.invoke())
        self.root.bind('a', lambda e: add_button.invoke())
        self.root.bind('l', lambda e: labels_button.invoke())
        self.root.bind('s', lambda e: self.save_button.invoke())
        self.root.bind('<Return>', lambda e: commit_button.invoke())

        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.root.bind("<Up>", self.on_arrow_key)
        self.root.bind("<Down>", self.on_arrow_key)
        self.root.bind("<Left>", self.on_arrow_key)
        self.root.bind("<Right>", self.on_arrow_key)
        self.root.bind("<Delete>", self.delete_object)

    def _get_segment_coords(self):
        # draw outline of a dart board to overlay on image
        radii = self.predict.scoring_radii * self.display_size
        angles = np.append(self.predict.segment_angles, 81)

        outer_distance = radii[-1]  # double ring
        inner_distance = radii[2]  # outer bull ring

        segment_coords = []

        for angle in angles:
            # a and o for adjacent and opposite sides of a right-angled triangle made by the segment
            outer_a = outer_distance * np.cos(np.deg2rad(angle))
            outer_o = (outer_distance ** 2 - outer_a ** 2) ** 0.5

            inner_a = inner_distance * np.cos(np.deg2rad(angle))
            inner_o = (inner_distance ** 2 - inner_a ** 2) ** 0.5

            if angle > 0:
                segment_coords.append(((self.display_size / 2 + outer_a, self.display_size / 2 + outer_o), (self.display_size / 2 + inner_a, self.display_size / 2 + inner_o)))
                segment_coords.append(((self.display_size / 2 - outer_a, self.display_size / 2 - outer_o), (self.display_size / 2 - inner_a, self.display_size / 2 - inner_o)))
            else:
                segment_coords.append(((self.display_size / 2 - outer_a, self.display_size / 2 + outer_o), (self.display_size / 2 - inner_a, self.display_size / 2 + inner_o)))
                segment_coords.append(((self.display_size / 2 + outer_a, self.display_size / 2 - outer_o), (self.display_size / 2 + inner_a, self.display_size / 2 - inner_o)))

        segment_coords = np.around(segment_coords)
        return segment_coords.astype(int)

    def _overlay_board_outline(self, image, display_size):
        colour = (255, 0, 0)
        # Define the coordinates of the board segments
        segment_coords = self._get_segment_coords()

        for segment in segment_coords:
            cv2.line(image, segment[0], segment[1], colour, 1)

        radii = np.around(self.predict.scoring_radii * display_size)
        radii = radii.astype(np.uint16)

        for radius in radii:
            cv2.circle(image, (int(display_size / 2), int(display_size / 2)), radius, colour, 1)

        return image

    def save_data(self):
        # snapshot the data now, on the main thread - self.img etc. will be
        # overwritten by the next render, and the disk I/O itself runs on a
        # background thread so it can't stall the UI
        img = self.img.copy()
        dart_coords_in_visit_imageplane = np.array(self.dart_coords_in_visit_imageplane, copy=True)
        calibration_coords = np.array(self.calibration_coords, copy=True)

        self.save_button.state(['disabled'])
        threading.Thread(target=self._save_data_worker, args=(img, dart_coords_in_visit_imageplane, calibration_coords), daemon=True).start()

    def _save_data_worker(self, img, dart_coords_in_visit_imageplane, calibration_coords):
        dir = 'data/images'

        # check files in dir to auto increment save file
        max_num = 0
        for file in os.listdir(dir):
            if file.startswith('dart_'):
                file_num = int(file[5:-4])
                max_num = max(max_num, file_num)

        new_num = str(max_num + 1)

        # Create the new file name
        image_path = os.path.join(dir, 'dart_' + new_num + '.jpg')
        cv2.imwrite(image_path, img)

        label_path = os.path.join(dir.replace('images', 'labels'), 'dart_' + new_num + '.txt')
        label = ""
        # transform from boardplane back to imageplane

        for dart in dart_coords_in_visit_imageplane:
            label += f'4 {np.round(dart[0], 6)} {np.round(dart[1], 6)} 0.025 0.025\n'

        for i in range(len(calibration_coords)):
            if np.all(calibration_coords[i] != -1):
                if i >= 4:
                    class_num = i + 1
                else:
                    class_num = i
                label += f'{class_num} {np.round(calibration_coords[i][0], 6)} {np.round(calibration_coords[i][1], 6)} 0.025 0.025\n'

        with open(label_path, 'w') as f:
            f.write(label)

        print(f'Saved image to {image_path}')
        self.root.after(0, lambda: self.save_button.state(['!disabled']))

    def move_object(self, x, y):
        if self.selected == 'calibration':
            self.canvas.coords(self.canvas_calibration[self.selected_index], x - 3, y - 3, x + 3, y + 3)
            self.video_processing.command_queue.put(MoveCalibration(self.selected_index, x / self.display_size, y / self.display_size))

        else:
            self.canvas.coords(self.canvas_darts['ovals'][self.selected_index], x - 3, y - 3, x + 3, y + 3)

            if self.display_labels.get():
                # Update score text position and border
                self.canvas.coords(self.canvas_darts['texts'][self.selected_index], x - 10, y + 15)
                self.canvas.coords(self.canvas_darts['borders'][self.selected_index], self.canvas.bbox(self.canvas_darts['texts'][self.selected_index]))

            if self.display_type.get() == 'boardplane':
                self.video_processing.command_queue.put(MoveDart(self.selected_index, x / self.display_size, y / self.display_size))
            elif self.display_type.get() == 'imageplane' and self.H_matrix is not None:
                # as the coords are stored in the boardplane, need to convert them
                coords = np.array([[x / self.display_size, y / self.display_size]])
                transformed_coords = self.predict.transform_to_boardplane(self.H_matrix[0], coords, self.crop_size)
                self.video_processing.command_queue.put(MoveDart(self.selected_index, transformed_coords[0, 0], transformed_coords[0, 1]))
            # else: imageplane but no homography yet (still calibrating) -
            # the oval being dragged is a raw live detection, not a
            # committed dart, so there's nothing meaningful to send

    def _add_dart(self):
        snap = self.video_processing.snapshot_box.read()
        if snap is not None and len(snap.dart_coords_in_visit) < 3:
            self.video_processing.command_queue.put(AddDart())

    def on_click(self, event):
        selected = self.canvas.find_overlapping(event.x - 5, event.y - 5, event.x + 5, event.y + 5)
        if selected:
            self.canvas.selected = selected[-1]  # select the top-most item
            if self.canvas.selected in self.canvas_darts['ovals']:
                self.selected = 'dart'
                self.selected_index = self.canvas_darts['ovals'].index(self.canvas.selected)
            elif self.canvas.selected in self.canvas_calibration:
                self.selected = 'calibration'
                self.selected_index = self.canvas_calibration.index(self.canvas.selected)
            else:
                self.selected_index = None
                self.selected = None

    def delete_object(self, event):
        if self.selected == 'calibration':
            self.video_processing.command_queue.put(DeleteCalibration(self.selected_index))
            self.selected_index = None
        else:
            self.video_processing.command_queue.put(DeleteDart(self.selected_index))
            self.selected_index = None

    def on_arrow_key(self, event):
        if self.selected_index is not None:
            dx = 0
            dy = 0
            if event.keysym == 'Up':
                dy = -1
            elif event.keysym == 'Down':
                dy = 1
            elif event.keysym == 'Left':
                dx = -1
            elif event.keysym == 'Right':
                dx = 1

            if self.selected == 'calibration':
                x1, y1, x2, y2 = self.canvas.coords(self.canvas_calibration[self.selected_index])
            else:
                x1, y1, x2, y2 = self.canvas.coords(self.canvas_darts['ovals'][self.selected_index])

            x = ((x1 + x2) / 2) + dx
            y = ((y1 + y2) / 2) + dy
            self.move_object(x, y)

    def on_drag(self, event):
        if self.selected_index is not None:
            x, y = event.x, event.y
            self.move_object(x, y)

    def update_scoreboard(self, darts_in_visit, score, remaining, fps):
        darts = [dart for dart in darts_in_visit if dart != '']
        if len(darts) == 0:
            self.visit_label.configure(text=f'')
        else:
            self.visit_label.configure(text=f'{", ".join(darts)} = {score}')
        self.visit_label.grid_configure(row=self.scorer.current_player + 2)

        if not self.demo_mode.get():
            self.fps_label.configure(text=f'FPS: {str(fps)}')

        for i in range(self.scorer.num_players):
            if i == self.scorer.current_player:
                font_ = self.current_player_font
                score = remaining
            else:
                font_ = self.text_font
                score = self.scorer.scores[i]

            self.player_name_labels[i].configure(font=font_)
            self.leg_labels[i].configure(text=self.scorer.leg_scores[i], font=font_)
            self.score_labels[i].configure(text=score, font=font_)
            self.avg_labels[i].configure(text=int(np.round(self.scorer.averages[i])), font=font_)

    def _render(self, snap):
        # still connecting - no frame captured yet, nothing to draw at all
        if snap.result is None:
            return

        result, crop_start, crop_size = snap.result, snap.crop_start, snap.crop_size
        calibration_coords, dart_coords = snap.calibration_coords, snap.dart_coords
        score, remaining, fps = snap.score, snap.remaining, snap.fps

        # snap.H_matrix is None until >=4/6 calibration markers are found; keep
        # showing the raw feed (below) in that case instead of leaving the
        # canvas blank, so the user can see the camera is alive and reposition
        # it/the board while waiting for calibration
        if snap.H_matrix is not None:
            self.H_matrix = snap.H_matrix
        transformed_dart_coords = np.array(snap.dart_coords_in_visit)
        self.crop_size = crop_size
        self.calibration_coords = calibration_coords
        # graphics to display no larger than 500 pixels
        self.img = result.orig_img[int(crop_start[1]):int(crop_start[1] + self.crop_size), int(crop_start[0]):int(crop_start[0] + self.crop_size)]

        calibration_mask = np.all(np.logical_and(self.calibration_coords >= 0, self.calibration_coords <= 1), axis=1)  # remove any calibration points not detected or detected outside of square crop

        if self.display_type.get() == 'boardplane' and snap.H_matrix is not None:
            GUI_img = cv2.warpPerspective(self.img, self.H_matrix[0], (self.crop_size, self.crop_size))
            GUI_img = cv2.resize(GUI_img, (self.display_size, self.display_size))
            GUI_img = self._overlay_board_outline(GUI_img, self.display_size)
            if self.display_predictions.get():
                dart_coords = transformed_dart_coords
                calibrations_to_plot = (np.round(self.predict.boardplane_calibration_coords[calibration_mask] * self.display_size)).astype(int)

        else:
            # also the fallback for 'boardplane' before calibration - there's
            # no homography to warp with yet, so show the raw feed instead
            GUI_img = cv2.resize(self.img, (self.display_size, self.display_size))
            if self.display_predictions.get():
                calibrations_to_plot = self.calibration_coords[calibration_mask]
                calibrations_to_plot = (np.round(calibrations_to_plot * self.display_size)).astype(int)  # convert to pixel coords
                if self.display_type.get() == 'imageplane' and snap.H_matrix is not None and len(transformed_dart_coords) > 0:  # must convert the committed dart coordinates back from boardplane to imageplane
                    self.inv_matrix = np.linalg.inv(self.H_matrix[0])
                    self.dart_coords_in_visit_imageplane = self.predict.transform_to_boardplane(self.inv_matrix, transformed_dart_coords, self.crop_size)
                    dart_coords = self.dart_coords_in_visit_imageplane

        self.canvas.delete('all')
        GUI_img = ImageTk.PhotoImage(image=Image.fromarray(GUI_img[:, :, ::-1]))
        # keep a reference past this function returning, else tkinter garbage-collects
        # the PhotoImage (deleting the underlying Tcl image data) before the canvas
        # actually gets around to drawing it - the redraw is no longer synchronous
        # with this call now that _render() runs from a root.after() poll instead of
        # ending with the old (removed) root.update()
        self._canvas_photo = GUI_img
        self.canvas.create_image(0, 0, image=GUI_img, anchor=NW)

        if self.display_predictions.get():
            if dart_coords.shape != (0,):
                dart_coords = (np.round(dart_coords * self.display_size)).astype(int)  # convert to pixel coords

            self.canvas_calibration = []
            if not self.demo_mode.get():
                for coords in calibrations_to_plot:
                    x, y = coords
                    oval = self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="", outline="white", width=1)
                    self.canvas_calibration.append(oval)

            self.canvas_darts = {'ovals': [], 'texts': [], 'borders': []}  # Store references to the ovals, texts and borders used to annotate the darts
            for i, coords in enumerate(dart_coords):
                x, y = coords
                oval = self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="", outline=self.dart_colours[i], width=2)
                self.canvas_darts['ovals'].append(oval)

                if self.display_type.get() != 'live' and self.display_labels.get():
                    # add text to canvas
                    score_text = self.canvas.create_text(x - 10, y + 15, text=snap.darts_in_visit[i], fill="black", font=self.graphics_font, anchor="w")
                    border = self.canvas.create_rectangle(self.canvas.bbox(score_text), fill=self.dart_colours[i])
                    self.canvas.tag_lower(score_text, self.canvas_darts['ovals'][0])  # keeps all ovals on top
                    self.canvas.tag_lower(border, score_text)  # keeps text on top of border
                    self.canvas_darts['texts'].append(score_text)
                    self.canvas_darts['borders'].append(border)

            if self.display_type.get() == 'live':
                inference_text = self.canvas.create_text(5, self.display_size - 15, text=f"Inference: {round(1000 / result.speed['inference'], 1)} FPS", fill="black", font=self.graphics_font, anchor="w")
                border = self.canvas.create_rectangle(self.canvas.bbox(inference_text), fill="white")
                self.canvas.tag_lower(border, inference_text)

                if self.display_labels.get():
                    # unlike the root GUI.py, result.boxes.xywh here is already in
                    # this frame's crop-pixel space (video_processing.py crops
                    # before running the model), so no crop_start subtraction.
                    box_coords = np.array(result.boxes.xywh[:, 0:2])
                    box_coords /= self.crop_size  # convert to normalised coords
                    box_coords = (np.round(box_coords * self.display_size)).astype(int)

                    dart_count = 0
                    for i, coords in enumerate(box_coords):
                        x, y = coords
                        # if dart, use dart colour, else use white
                        if result.boxes.cls[i] == 4:
                            colour = self.dart_colours[dart_count % 3]
                            dart_count += 1
                        else:
                            colour = "white"
                        conf_text = self.canvas.create_text(x - 10, y + 15, text=str(round(float(result.boxes.conf[i]), 2)), fill="black", font=self.graphics_font, anchor="w")
                        border = self.canvas.create_rectangle(self.canvas.bbox(conf_text), fill=colour)
                        self.canvas.tag_lower(border, conf_text)

        self.update_scoreboard(snap.darts_in_visit, score, remaining, fps)


if __name__ == '__main__':
    GUI(parse_args()).launch()
