"""Motion Speed 패널 — 실행 속도. 배율 둘(스캔·이동), 각각 슬라이더 하나와 숫자 둘.

구간의 종류마다 다른 쌍이 시간을 정한다: 보간 구간(viewpoint 사이, tilt)은 EE 선·각속도, 플래닝
구간(transit, Plan to Start/HOME)은 관절 속도·가속도 배율(MoveIt 과 같은 joint_limits.yaml 의 scaling
factor). 결합 모델은 common/speed_model.py. 생성기 셋(스캔·tilt·Plan to Start/HOME)이 cli_args() 가
주는 같은 플래그 문자열을 붙인다 — 값은 생성 시점에 CSV 의 time 열로 구워진다.
"""

from __future__ import annotations

from common import speed_model as _speed


class SpeedPanel:
    def __init__(self, window):
        self.w = window
        self.sliders = {}
        self._syncing = False

    def build(self):
        """실행 속도 — 배율 둘(스캔·이동), 각각 슬라이더 하나와 숫자 둘.

        구간의 종류마다 다른 쌍이 시간을 정한다. 보간 구간(viewpoint 사이, tilt)은 EE 선·각속도,
        플래닝 구간(transit, Plan to Start/HOME)은 관절 속도·가속도 배율 — MoveIt 과 같은
        joint_limits.yaml 에 같은 뜻의 scaling factor 를 곱한다(RViz 의 Velocity/Acceleration
        Scaling 과 같은 수). 생성기 셋(Generate Scan Motion / Generate Tilt Motion / Plan to
        Start·HOME)이 모두 같은 값을 쓴다. 궤적 CSV 의 time 열은 생성 시점에 구워지므로
        **다시 생성해야** 로봇 속도가 바뀐다 — 그래서 Generate 패널 위다.
        """
        ui = self.w._ui
        frame = ui.CollapsableFrame("Motion Speed", height=0, collapsed=True)
        self.w._inspection_frames.append(frame)
        vs0, as0 = _speed.transit_base()
        self.sliders = {}
        with frame:
            with ui.VStack(spacing=4):
                ui.Label(
                    "Two speed factors, baked into the CSV at generate time. Scan factor: "
                    "interpolated segments (between viewpoints, tilt) follow EE linear/angular "
                    "speed. Transit factor: motion-planned segments follow joint velocity/"
                    "acceleration scaling - the same joint_limits.yaml and the same 0-1 scaling "
                    "numbers as MoveIt/RViz. Speed x f, acceleration x f^2; drag a slider or "
                    "type any number and its group follows.",
                    height=96, word_wrap=True)
                # (그룹, 슬라이더 라벨, 범위, [(필드 키, 라벨, 기본값)])
                groups = (
                    ("scan", "scan factor (interpolated)",
                     (_speed.SCAN_FACTOR_MIN, _speed.SCAN_FACTOR_MAX),
                     (("scan_ee", "EE speed [mm/s]", _speed.SCAN_BASE["ee_mm_s"]),
                      ("scan_ang", "EE angular [deg/s]", _speed.SCAN_BASE["ee_angular_deg_s"]))),
                    ("transit", "transit factor (planned)",
                     (_speed.TRANSIT_FACTOR_MIN, _speed.transit_factor_max()),
                     (("transit_vs", "joint velocity scaling", vs0),
                      ("transit_as", "joint acceleration scaling", as0))),
                )
                for group, label, (lo, hi), fields in groups:
                    with ui.HStack(height=22, spacing=6):
                        ui.Label(label, width=200)
                        model = ui.SimpleFloatModel(1.0)
                        self.sliders[group] = model
                        self.w._lock(ui.FloatSlider(model, min=lo, max=hi))
                        self.w._fields[f"{group}_factor"] = self.w._num_field(1.0, width=70)
                    with ui.HStack(height=22, spacing=6):
                        ui.Spacer(width=24)
                        for key, flabel, base in fields:
                            ui.Label(flabel, width=160)
                            # _num_field 는 _lock 까지 한다 — 생성이 도는 중에 값을 고치면
                            # 화면의 숫자와 실제로 구워지는 값이 달라진다(명령줄은 이미 떠났다).
                            self.w._fields[key] = self.w._num_field(float(base), width=80)
                ui.Label(
                    f"scan factor {_speed.SCAN_FACTOR_MIN:g} - {_speed.SCAN_FACTOR_MAX:g}; "
                    f"transit factor {_speed.TRANSIT_FACTOR_MIN:g} - "
                    f"{_speed.transit_factor_max():g} (both scalings stay <= 1.0 = robot limit). "
                    "Start/stop, corners and scan/transit seams ramp within the acceleration limit.",
                    height=44, word_wrap=True, style=self.w._DIM_WIDGET_STYLE)
                # 결합: 그룹 안에서 어느 쪽이 바뀌든 그 그룹의 배율 f 를 정하고 나머지에 쓴다.
                # 재진입 가드로 순환을 막고, 방금 편집 중인 칸은 되쓰지 않는다 — 타자 도중 값을
                # 덮어쓰면 입력이 깨진다.
                self._syncing = False
                for group, _label, _range, fields in groups:
                    self.sliders[group].add_value_changed_fn(
                        lambda _m, g=group: self._on_changed(g, "slider"))
                    for key in (f"{group}_factor", *(k for k, _l, _b in fields)):
                        self.w._fields[key].add_value_changed_fn(
                            lambda _m, g=group, k=key: self._on_changed(g, k))

    # 그룹별 (필드 키 → speed_model 의 값 이름). 배율 ↔ 숫자 환산은 전부 speed_model 이 한다.
    _SPEED_FIELDS = {
        "scan": {"scan_ee": "ee_mm_s", "scan_ang": "ee_angular_deg_s"},
        "transit": {"transit_vs": "velocity_scaling", "transit_as": "acceleration_scaling"},
    }

    def _factor_from(self, group: str, source: str) -> float:
        """편집된 곳 하나에서 그 그룹의 배율 f 를 역산한다."""
        if source == "slider":
            return float(self.sliders[group].get_value_as_float())
        if source == f"{group}_factor":
            return float(self.w._get_field(source, float))
        name = self.w._SPEED_FIELDS[group][source]
        value = float(self.w._get_field(source, float))
        return (_speed.scan_factor_from(name, value) if group == "scan"
                else _speed.transit_factor_from(name, value))

    def _on_changed(self, group: str, source: str):
        if self._syncing:
            return
        self._syncing = True
        try:
            f = self._factor_from(group, source)
            values = _speed.scan_values(f) if group == "scan" else _speed.transit_values(f)
            targets = {f"{group}_factor": f}
            targets.update({key: values[name] for key, name in self.w._SPEED_FIELDS[group].items()})
            # 슬라이더는 자기 범위로 스스로 잘린다. 숫자 칸은 타자 중이라 잘라 되쓰지 않고
            # 표시만 따라간다 — 실제 쓰는 값은 _timing_cli_args 가 범위로 자른다.
            if source != "slider":
                clamp = _speed.clamp_scan if group == "scan" else _speed.clamp_transit
                self.sliders[group].set_value(clamp(f))
            for key, value in targets.items():
                if key != source:
                    self.w._fields[key].set_value(float(value))
        finally:
            self._syncing = False

    def cli_args(self) -> str:
        """두 배율 → CLI 플래그 문자열. 생성기 셋이 같은 문자열을 붙인다.

        넷(EE 선·각속도, 관절 속도·가속도 배율)을 배율에서 만들어 넘긴다. 최소 구간시간은
        넘기지 않는다 — settings.py 기본값이 쓰인다.
        """
        return _speed.cli_args(float(self.w._get_field("scan_factor", float)),
                               float(self.w._get_field("transit_factor", float)))
