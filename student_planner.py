"""학생 자율주차 알고리즘 모듈 (A* 전역 경로 + 라인/장애물 회피 + 전진 주차).

이 파일만 수정하면 되고, 네트워킹/IPC 관련 코드는 `ipc_client.py`에서
자동으로 처리됩니다. 이 버전에서는

1) 시뮬레이터가 보내주는 격자 맵에서
   - stationary(고정 장애물)
   - parked(주차된 차)
   - lines(주차선/차선)
   을 모두 받아서 장애물 격자를 만들고
2) 이 격자를 기반으로 A* 전역 경로를 계산하고
3) 레이캐스팅 기반 로컬 회피 제어 + 슬롯 근처 전용 parking 제어로
   전진 + 짧은 후진 왕복을 활용해서 슬롯 안으로 진입합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import heapq
from collections import deque


def pretty_print_map_summary(map_payload: Dict[str, Any]) -> None:
    extent = map_payload.get("extent") or [None, None, None, None]
    slots = map_payload.get("slots") or []
    occupied = map_payload.get("occupied_idx") or []
    free_slots = len(slots) - sum(1 for v in occupied if v)
    print("[algo] map extent :", extent)
    print("[algo] total slots:", len(slots), "/ free:", free_slots)

    grid = map_payload.get("grid") or {}
    stationary = grid.get("stationary")
    parked = grid.get("parked")
    if stationary is not None:
        rows = len(stationary)
        cols = len(stationary[0]) if rows > 0 else 0
        print(f"[algo] stationary grid: {rows} x {cols}")
    if parked is not None:
        rows = len(parked)
        cols = len(parked[0]) if rows > 0 else 0
        print(f"[algo] parked grid    : {rows} x {cols}")


def _angle_wrap(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class PlannerSkeleton:

    # 차 사이즈(매개변수)
    Lf: float = 1.6
    Lr: float = 1.4 #정확한 크기는 조정필요

    # 맵
    extent: Optional[Tuple[float, float, float, float]] = None  # (xmin, xmax, ymin, ymax)
    cell_size: float = 0.5
    rows: int = 0
    cols: int = 0
    occ_raw: Optional[List[List[int]]] = None
    occ_inflated: Optional[List[List[int]]] = None

    last_debug_time: float = -1.0

    # A* 경로
    waypoints: List[Tuple[float, float]] = None
    current_wp_index: int = 0
    last_plan_time: float = -1.0
    replan_interval: float = 5.0  # s

    goal_reached: bool = False
    parking_phase: str = "approach"
    parking_mode_active: bool = False

    # micro allign 관련
    micro_step: int = 0
    micro_next_switch_time: float = 0.0

    map_data: Optional[Dict[str, Any]] = None
    obstacle_rects: List[Tuple[float, float, float, float]] = None
    wall_rects: List[Tuple[float, float, float, float]] = None
    slot_rects: List[Tuple[float, float, float, float]] = None

    def __post_init__(self) -> None:
        if self.waypoints is None:
            self.waypoints = []
        if self.obstacle_rects is None:
            self.obstacle_rects = []
        if self.wall_rects is None:
            self.wall_rects = []
        if self.slot_rects is None:
            self.slot_rects = []

    # ---------------------------------------

    def _rear_to_front_axle(self, x: float, y: float, yaw: float) -> Tuple[float, float]:
        fx = x + self.Lf * math.cos(yaw)
        fy = y + self.Lf * math.sin(yaw)
        return fx, fy

    # ---------------------------------------
    # 직사각형 장애물 그리는 함수

    def _mark_rect_obstacle(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        grid: List[List[int]],
    ) -> None:
        if self.extent is None or self.rows == 0 or self.cols == 0:
            return

        ex_min, ex_max, ey_min, ey_max = self.extent
        cell = max(self.cell_size, 1e-3)

        xmin_cl = max(xmin, ex_min)
        xmax_cl = min(xmax, ex_max)
        ymin_cl = max(ymin, ey_min)
        ymax_cl = min(ymax, ey_max)
        if xmin_cl >= xmax_cl or ymin_cl >= ymax_cl:
            return

        col_min = int(math.floor((xmin_cl - ex_min) / cell))
        col_max = int(math.floor((xmax_cl - ex_min) / cell))
        col_min = max(0, min(self.cols - 1, col_min))
        col_max = max(0, min(self.cols - 1, col_max))

        from_bottom_min = int(math.floor((ymin_cl - ey_min) / cell))
        from_bottom_max = int(math.floor((ymax_cl - ey_min) / cell))
        row_bottom = self.rows - 1 - from_bottom_min
        row_top    = self.rows - 1 - from_bottom_max

        row_top = max(0, min(self.rows - 1, row_top))
        row_bottom = max(0, min(self.rows - 1, row_bottom))

        for r in range(row_top, row_bottom + 1):
            row_data = grid[r]
            for c in range(col_min, col_max + 1):
                row_data[c] = 1

    # ----------------------------------------------------------------------
    # set_map()

    def set_map(self, map_payload: Dict[str, Any]) -> None:
        self.map_data = map_payload
        pretty_print_map_summary(map_payload)

        self.extent = tuple(float(x) for x in map_payload.get("extent", [0, 0, 0, 0]))  # type: ignore[arg-type]
        self.cell_size = float(map_payload.get("cellSize", 0.5))

        grid = map_payload.get("grid") or {}
        stationary = grid.get("stationary")

        if stationary is None:
            print("[algo] WARNING: no 'stationary' grid in map_payload['grid']")
            self.rows = self.cols = 0
            self.occ_raw = None
            self.occ_inflated = None
            return

        self.rows = len(stationary)
        self.cols = len(stationary[0]) if self.rows > 0 else 0

        occ_raw: List[List[int]] = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

        walls = map_payload.get("walls_rects") or []
        for rect in walls:
            if len(rect) < 4:
                continue
            xmin, xmax, ymin, ymax = map(float, rect[:4])
            self._mark_rect_obstacle(xmin, xmax, ymin, ymax, occ_raw)

        slots = map_payload.get("slots") or []
        occupied = map_payload.get("occupied_idx") or []
        for idx, rect in enumerate(slots):
            if idx >= len(occupied) or not occupied[idx]:
                continue
            if len(rect) < 4:
                continue
            xmin, xmax, ymin, ymax = map(float, rect[:4])
            self._mark_rect_obstacle(xmin, xmax, ymin, ymax, occ_raw)

        # line도 장애물로
        self._rasterize_lines_into_grid(map_payload, occ_raw)

        self.occ_raw = occ_raw

        # obstacle inflation'
        # 장애물 피해가는 알고리즘 만들지 말고, 이 값을 조정할걸 그랬나....
        inflate_radius_m = 1.2
        radius_cells = max(1, int(math.ceil(inflate_radius_m / max(self.cell_size, 1e-3))))
        print(f"[algo] obstacle inflation radius (cells): {radius_cells}")

        inflated = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        for r in range(self.rows):
            for c in range(self.cols):
                if occ_raw[r][c] == 0:
                    continue
                for dr in range(-radius_cells, radius_cells + 1):
                    for dc in range(-radius_cells, radius_cells + 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < self.rows and 0 <= cc < self.cols:
                            inflated[rr][cc] = 1

        self.occ_inflated = inflated

        # 초기화
        self.waypoints = []
        self.current_wp_index = 0
        self.last_plan_time = -1.0
        self.last_debug_time = -1.0
        self.goal_reached = False
        self.parking_phase = "approach" # 기본 - approach 단계로 설정
        self.parking_mode_active = False
        self.micro_step = 0
        self.micro_next_switch_time = 0.0

        self._build_obstacles_from_map()

    # ------------------------------------
    # 좌표 변환 함수들

    def _world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        if not self.extent or self.rows == 0 or self.cols == 0:
            return 0, 0
        xmin, xmax, ymin, ymax = self.extent

        col = int(math.floor((x - xmin) / self.cell_size))
        row_from_bottom = int(math.floor((y - ymin) / self.cell_size))
        row = self.rows - 1 - row_from_bottom

        row = int(_clamp(row, 0, self.rows - 1))
        col = int(_clamp(col, 0, self.cols - 1))
        return row, col

    def _grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        if not self.extent or self.rows == 0 or self.cols == 0:
            return 0.0, 0.0
        xmin, xmax, ymin, ymax = self.extent

        xmin_cell = xmin + col * self.cell_size
        xmax_cell = xmin_cell + self.cell_size
        ymax_cell = ymax - row * self.cell_size
        ymin_cell = ymax_cell - self.cell_size

        cx = 0.5 * (xmin_cell + xmax_cell)
        cy = 0.5 * (ymin_cell + ymax_cell)
        return cx, cy

    def _is_free(self, row: int, col: int) -> bool:
        if self.occ_inflated is None:
            return True
        if row < 0 or col < 0 or row >= self.rows or col >= self.cols:
            return False
        return self.occ_inflated[row][col] == 0

    def _find_nearest_free_cell(self, row: int, col: int, max_radius: int = 8) -> Optional[Tuple[int, int]]:
        if self._is_free(row, col):
            return row, col
        for radius in range(1, max_radius + 1):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    rr, cc = row + dr, col + dc
                    if not (0 <= rr < self.rows and 0 <= cc < self.cols):
                        continue
                    if self._is_free(rr, cc):
                        return rr, cc
        return None

    # 선 -> 격자 변환 함수
    def _rasterize_lines_into_grid(self, map_payload: Dict[str, Any], grid: List[List[int]]) -> None:
        lines = map_payload.get("lines")
        if not lines or self.extent is None or self.rows == 0 or self.cols == 0:
            return

        samples_per_meter = 4
        count_cells = 0
        for seg in lines:
            if len(seg) != 4:
                continue
            x1, y1, x2, y2 = map(float, seg)
            length = math.hypot(x2 - x1, y2 - y1)
            if length < 1e-6:
                continue
            steps = max(1, int(length * samples_per_meter))
            for i in range(steps + 1):
                t = i / steps
                x = x1 + (x2 - x1) * t
                y = y1 + (y2 - y1) * t
                r, c = self._world_to_grid(x, y)
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    if grid[r][c] == 0:
                        grid[r][c] = 1
                        count_cells += 1
        print(f"[algo] rasterized lines into occ_raw cells: {count_cells}")

    # ----------------------------------------------------------------------
    # 디버그 출력

    def _debug_check_roundtrip(self) -> None:
        if not self.extent or self.rows == 0 or self.cols == 0:
            return
        xmin, xmax, ymin, ymax = self.extent
        tests = [
            (xmin + 1.0, ymin + 1.0),
            (xmin + 5.0, ymin + 10.0),
            (xmax - 1.0, ymax - 1.0),
        ]
        print("[debug] round-trip world -> grid -> world:")
        for (x, y) in tests:
            r, c = self._world_to_grid(x, y)
            x2, y2 = self._grid_to_world(r, c)
            dx, dy = x2 - x, y2 - y
            print(
                f"  (x,y)=({x:.2f},{y:.2f}) -> (r,c)=({r},{c}) "
                f"-> ({x2:.2f},{y2:.2f}), error=({dx:.2f},{dy:.2f})"
            )

    def _debug_print_small_occupancy(self, center_x: float, center_y: float, size_m: float = 10.0) -> None:
        if self.occ_inflated is None or self.extent is None:
            print("[debug] no occ grid yet")
            return

        cr, cc = self._world_to_grid(center_x, center_y)
        radius_cells = int(size_m / max(self.cell_size, 1e-3) / 2)
        radius_cells = max(1, radius_cells)
        print(
            f"[debug] local inflated occupancy around ({center_x:.1f},{center_y:.1f}) "
            f"~ {2 * radius_cells + 1}x{2 * radius_cells + 1} cells"
        )

        for r in range(cr + radius_cells, cr - radius_cells - 1, -1):
            row_chars: List[str] = []
            for c in range(cc - radius_cells, cc + radius_cells + 1):
                if not (0 <= r < self.rows and 0 <= c < self.cols):
                    row_chars.append(" ")
                else:
                    row_chars.append("#" if self.occ_inflated[r][c] != 0 else ".")
            print("".join(row_chars))

    def _debug_print_full_map(
        self,
        use_inflated: bool = True,
        every_n_rows: int = 2,
        every_n_cols: int = 2,
    ) -> None:
        grid = self.occ_inflated if use_inflated else self.occ_raw
        if grid is None or self.rows == 0 or self.cols == 0:
            print("[debug] full map: no grid")
            return

        print("[debug] ===== FULL MAP (top->bottom) =====")
        for r in range(0, self.rows, every_n_rows):
            row_chars: List[str] = []
            for c in range(0, self.cols, every_n_cols):
                row_chars.append("#" if grid[r][c] != 0 else ".")
            print("".join(row_chars))
        print("[debug] ===== END FULL MAP =====")

    # --------------------------------------------------------
    # 목표 슬롯까지 장애물 존재여부 체크

    def _has_clear_line_to_goal(self, sx: float, sy: float,
                                gx: float, gy: float) -> bool:
        if self.occ_inflated is None or self.extent is None:
            return True

        dx = gx - sx
        dy = gy - sy
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return True

        step = max(self.cell_size * 0.5, 0.2)
        n_steps = int(dist / step)

        for i in range(n_steps + 1):
            t = i / max(n_steps, 1)
            x = sx + dx * t
            y = sy + dy * t
            r, c = self._world_to_grid(x, y)
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if self.occ_inflated[r][c] != 0:
                    return False
        return True

    # ----------------------------------------------------------------------
    # A* 경로 계획
    # ----------------------------------------------------------------------

    # dfs로 좌표별로 장애물과 거리 계산
    def _build_clearance_grid(self) -> None:
        if self.occ_inflated is None:
            self.clearance_grid = None
            self.clearance_max_dist = 0
            return

        occ = self.occ_inflated
        rows = len(occ)
        cols = len(occ[0])

        # 패널티 부여할 장애물 최대거리 (너무 커지면 연산량 문제로 꺼짐)
        MAX_CLEARANCE_CELLS = 10

        INF = MAX_CLEARANCE_CELLS + 1
        dist = [[INF] * cols for _ in range(rows)]
        q = deque()

        # 기본 0 세팅
        for r in range(rows):
            for c in range(cols):
                if occ[r][c]:
                    dist[r][c] = 0
                    q.append((r, c))

        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while q:
            r, c = q.popleft()
            d = dist[r][c]
            if d >= MAX_CLEARANCE_CELLS:
                continue

            nd = d + 1
            for dr, dc in dirs:
                rr = r + dr
                cc = c + dc
                if 0 <= rr < rows and 0 <= cc < cols and not occ[rr][cc]:
                    if dist[rr][cc] > nd:
                        dist[rr][cc] = nd
                        q.append((rr, cc))

        self.clearance_grid = dist
        self.clearance_max_dist = MAX_CLEARANCE_CELLS

    # 장애물에 가까운 칸에 패널티 부여 (차등 0 ~ 0.9...)
    def _obstacle_proximity_penalty(self, r: int, c: int) -> float:
        if getattr(self, "clearance_grid", None) is None:
            return 0.0

        rows = len(self.clearance_grid)
        cols = len(self.clearance_grid[0])
        if not (0 <= r < rows and 0 <= c < cols):
            return 0.0

        d = self.clearance_grid[r][c]  # 장애물까지 거리

        NEAR = self.clearance_max_dist

        if d <= 0 or d > NEAR:
            return 0.0

        W_MAX = 1 #부여할 가중치 (일부러 과도하게 잡음)
        # -> 나중에 맵 복잡해지면 이것때문에 가까운길 피해갈수도 있음)

        # d=1일 때 가장 크고, d=10일 때 가장 작도록
        alpha = (NEAR + 1 - d) / (NEAR + 1)
        return W_MAX * alpha

    # 최종 A* 알고리즘 계획 함수
    def _plan_path_a_star(self, sx: float, sy: float, gx: float, gy: float, t: float = 0.0) -> bool:
        if self.occ_inflated is None:
            return False

        self._build_clearance_grid()

        start_rc = self._world_to_grid(sx, sy)
        goal_rc = self._world_to_grid(gx, gy)

        start_rc = self._find_nearest_free_cell(*start_rc) or start_rc
        goal_rc = self._find_nearest_free_cell(*goal_rc) or goal_rc

        if not self._is_free(*start_rc) or not self._is_free(*goal_rc):
            print("[algo] A*: start or goal is blocked, cannot plan.")
            return False

        sr, sc = start_rc
        gr, gc = goal_rc

        open_heap: List[Tuple[float, int, int]] = []
        heapq.heappush(open_heap, (0.0, sr, sc))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {(sr, sc): 0.0}

        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]

        NMAX = 20000
        expanded = 0

        while open_heap and expanded < NMAX:
            _, r, c = heapq.heappop(open_heap)
            expanded += 1

            if (r, c) == (gr, gc):
                break

            for dr, dc in neighbors:
                rr, cc = r + dr, c + dc
                if not self._is_free(rr, cc):
                    continue

                step_cost = math.hypot(dr, dc)

                # 장애물 근접 패널티
                proximity_penalty = self._obstacle_proximity_penalty(rr, cc)

                new_g = g_score[(r, c)] + step_cost + proximity_penalty

                if new_g < g_score.get((rr, cc), 1e12):
                    g_score[(rr, cc)] = new_g
                    h = math.hypot(gr - rr, gc - cc)
                    f = new_g + h
                    heapq.heappush(open_heap, (f, rr, cc))
                    came_from[(rr, cc)] = (r, c)

        if (gr, gc) not in came_from and (gr, gc) != (sr, sc):
            print("[algo] A*: failed to reach goal; expanded", expanded)
            return False

        path_cells: List[Tuple[int, int]] = [(gr, gc)]
        cur = (gr, gc)
        while cur != (sr, sc):
            cur = came_from.get(cur)
            if cur is None:
                break
            path_cells.append(cur)
        path_cells.reverse()

        downsampled: List[Tuple[int, int]] = []
        SKIP = 2
        for i, rc in enumerate(path_cells):
            if i == 0 or i == len(path_cells) - 1 or i % SKIP == 0:
                downsampled.append(rc)

        self.waypoints = [self._grid_to_world(r, c) for (r, c) in downsampled]
        self.current_wp_index = 0
        self.last_plan_time = t

        print(f"[algo] A* planned {len(self.waypoints)} waypoints (expanded {expanded} nodes)")
        return True

    # ----------------------------------------------------------------------
    # 장애물 설정

    def _build_obstacles_from_map(self) -> None:
        self.obstacle_rects.clear()
        self.wall_rects.clear()
        self.slot_rects.clear()

        if not self.map_data:
            return

        walls = self.map_data.get("walls_rects") or []
        slots = self.map_data.get("slots") or []
        occupied = self.map_data.get("occupied_idx") or []

        for rect in walls:
            if len(rect) < 4:
                continue
            xmin, xmax, ymin, ymax = map(float, rect[:4])
            r = (xmin, xmax, ymin, ymax)
            self.wall_rects.append(r)
            self.obstacle_rects.append(r)

        for idx, rect in enumerate(slots):
            if len(rect) < 4:
                continue
            xmin, xmax, ymin, ymax = map(float, rect[:4])
            r = (xmin, xmax, ymin, ymax)
            self.slot_rects.append(r)

            if idx < len(occupied) and occupied[idx]:
                self.obstacle_rects.append(r)

    # ----------------------------------------------------------------------
    # 슬롯/거리 유틸
    # ----------------------------------------------------------------------

    def _extract_goal_rect(
        self, obs: Dict[str, Any]
    ) -> Optional[Tuple[float, float, float, float]]:
        slot = obs.get("target_slot")
        if not slot or len(slot) < 4:
            return None
        xmin, xmax, ymin, ymax = map(float, slot[:4])
        return (xmin, xmax, ymin, ymax)

    def _target_point_from_slot(
        self, slot_rect: Optional[Tuple[float, float, float, float]]
    ) -> Tuple[float, float]:
        if slot_rect is None:
            return 0.0, 0.0
        xmin, xmax, ymin, ymax = slot_rect
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        return cx, cy

    # ----------------------------------------------------------------------
    # repulsion 관련 코드 - 현재는 이 코드 안쓰일 것 같긴 해요

    def _compute_repulsion(
        self,
        x: float,
        y: float,
        safety_buffer: float,
    ) -> Tuple[float, float, float]:
        rep_x = 0.0
        rep_y = 0.0
        eff_min_dist = float("inf")

        for rect in self.obstacle_rects:
            xmin, xmax, ymin, ymax = rect
            cx = min(max(x, xmin), xmax)
            cy = min(max(y, ymin), ymax)
            dx = x - cx
            dy = y - cy
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                dist = 1e-6

            d = dist - safety_buffer
            if d < 1.5:
                eff_min_dist = min(eff_min_dist, max(d, 0.0))
                strength = 4.0 / max(d, 0.2) ** 2
                rep_x += strength * (dx / dist)
                rep_y += strength * (dy / dist)

        # 맵 외곽선
        if self.extent is not None:
            xmin, xmax, ymin, ymax = self.extent
            border_influence = 3.0

            d_left = (x - xmin) - safety_buffer
            if d_left < border_influence:
                eff_min_dist = min(eff_min_dist, d_left)
                d = max(d_left, 0.2)
                rep_x += 5.0 / d ** 2

            d_right = (xmax - x) - safety_buffer
            if d_right < border_influence:
                eff_min_dist = min(eff_min_dist, d_right)
                d = max(d_right, 0.2)
                rep_x -= 5.0 / d ** 2

            d_bottom = (y - ymin) - safety_buffer
            if d_bottom < border_influence:
                eff_min_dist = min(eff_min_dist, d_bottom)
                d = max(d_bottom, 0.2)
                rep_y += 5.0 / d ** 2

            d_top = (ymax - y) - safety_buffer
            if d_top < border_influence:
                eff_min_dist = min(eff_min_dist, d_top)
                d = max(d_top, 0.2)
                rep_y -= 5.0 / d ** 2

        return rep_x, rep_y, eff_min_dist

    # ----------------------------------------------------------------------
    # 레이 기반 목표 선택

    def _pick_local_goal_with_rays(
        self, x: float, y: float, gx: float, gy: float
    ) -> Optional[Tuple[float, float]]:
        if self.occ_inflated is None or self.extent is None:
            return None

        base_angle = math.atan2(gy - y, gx - x)
        N_RAYS = 24
        ANGLE_SPAN = math.radians(120.0)
        MAX_DIST = 6.0
        STEP = max(self.cell_size * 0.75, 0.3)
        MIN_CLEAR = 1.5

        best_score = -1e9
        best_angle = None
        best_dist = 0.0

        for i in range(N_RAYS):
            offset = (i / (N_RAYS - 1) - 0.5) * ANGLE_SPAN
            ang = base_angle + offset

            dist = 0.0
            hit = False
            max_steps = int(MAX_DIST / STEP)
            for _ in range(max_steps):
                dist += STEP
                px = x + dist * math.cos(ang)
                py = y + dist * math.sin(ang)
                row, col = self._world_to_grid(px, py)
                if not (0 <= row < self.rows and 0 <= col < self.cols):
                    dist -= STEP
                    hit = True
                    break
                if self.occ_inflated[row][col] != 0:
                    dist -= STEP
                    hit = True
                    break

            if dist < MIN_CLEAR:
                continue

            align = math.cos(_angle_wrap(ang - base_angle))
            dist_norm = dist / MAX_DIST
            score = 1.0 * align + 1.0 * (dist_norm ** 2)

            if score > best_score:
                best_score = score
                best_angle = ang
                best_dist = dist

        if best_angle is None:
            return None

        step_dist = min(best_dist * 0.7, 3.0)
        lx = x + step_dist * math.cos(best_angle)
        ly = y + step_dist * math.sin(best_angle)
        return lx, ly

    # ----------------------------------------------------------------------
    # compute_control()

    def compute_control(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        if self.extent is None or self.occ_inflated is None:
            return {"steer": 0.0, "accel": 0.0, "brake": 0.5, "gear": "D"}

        t = float(obs.get("t", 0.0))
        state = obs.get("state", {}) or {}
        limits = obs.get("limits", {}) or {}

        x = float(state.get("x", 0.0))
        y = float(state.get("y", 0.0))
        yaw = float(state.get("yaw", 0.0))
        v = float(state.get("v", 0.0))

        fx, fy = self._rear_to_front_axle(x, y, yaw)

        maxSteer = float(limits.get("maxSteer", 0.6))
        maxAccel = float(limits.get("maxAccel", 1.0))
        maxBrake = float(limits.get("maxBrake", 1.0))
        L = float(limits.get("L", 2.6))

        goal_rect = self._extract_goal_rect(obs)
        if goal_rect is None:
            return {"steer": 0.0, "accel": 0.0, "brake": 0.8, "gear": "D"}
        gx, gy = self._target_point_from_slot(goal_rect)

        dist_goal_front = math.hypot(gx - fx, gy - fy)
        dist_goal_rear  = math.hypot(gx - x,  gy - y)

        sxmin, sxmax, symin, symax = goal_rect
        margin = 0.05

        rear_inside_slot = (
            sxmin + margin <= x <= sxmax - margin
            and symin + margin <= y <= symax - margin
        )

        slot_depth = max(abs(symax - symin), abs(sxmax - sxmin), 1e-3)

        # 멈추는 정도 - 조정 필요
        deep_enough = rear_inside_slot and (dist_goal_rear <= slot_depth * 0.35)

        if deep_enough:
            self.parking_mode_active = False
            self.parking_phase = "approach"
            self.micro_step = 0
            return {
                "steer": 0.0,
                "accel": 0.0,
                "brake": maxBrake,
                "gear": "D",
            }

        # 맵 확인
        DEBUG_INTERVAL = 0.7
        if self.last_debug_time < 0.0 or (t - self.last_debug_time) >= DEBUG_INTERVAL:
            self._debug_print_small_occupancy(fx, fy, size_m=15.0)
            self.last_debug_time = t

        # 이동/parking 전환 - 도착지점 4m 이내로 들어왔을때
        if (not self.parking_mode_active) and dist_goal_front < 4.0 and self._has_clear_line_to_goal(fx, fy, gx, gy):
            self.parking_mode_active = True
            self.parking_phase = "approach"
            self.micro_step = 0

        if not self.parking_mode_active:
            return self._compute_global_control(
                t, x, y, yaw, v,
                fx, fy,
                gx, gy,
                maxSteer, maxAccel, maxBrake,
            )
        else:
            return self._compute_parking_control_with_reverse(
                t,
                x, y, yaw, v,
                gx, gy,
                dist_goal_rear,
                goal_rect,
                maxSteer, maxAccel, maxBrake, L,
            )

    # ----------------------------------------------------------------------
    # A* 기반 차량 이동 - 특정 거리에서 목표 속도 도달하는것이 목표

    def _compute_global_control(
        self,
        t: float,
        x: float, y: float, yaw: float, v: float,
        fx: float, fy: float,
        gx: float, gy: float,
        maxSteer: float, maxAccel: float, maxBrake: float,
    ) -> Dict[str, Any]:
        dist_goal = math.hypot(gx - fx, gy - fy)
        need_plan = False
        if not self.waypoints:
            need_plan = True
        elif self.last_plan_time < 0.0 or (t - self.last_plan_time) > self.replan_interval:
            need_plan = True
        elif self.current_wp_index < len(self.waypoints):
            wx, wy = self.waypoints[self.current_wp_index]
            if math.hypot(wx - fx, wy - fy) > 5.0:
                need_plan = True

        if need_plan:
            planned = self._plan_path_a_star(fx, fy, gx, gy, t)
            if not planned:
                self.waypoints = []
                self.current_wp_index = 0

        if self.waypoints:
            while self.current_wp_index < len(self.waypoints) - 1:
                wx, wy = self.waypoints[self.current_wp_index]
                if math.hypot(wx - fx, wy - fy) < 1.0:
                    self.current_wp_index += 1
                else:
                    break
            lx, ly = self.waypoints[self.current_wp_index]
        else:
            lx, ly = gx, gy

        local_from_rays = self._pick_local_goal_with_rays(fx, fy, lx, ly)
        if local_from_rays is not None:
            lx, ly = local_from_rays

        desired_yaw = math.atan2(ly - fy, lx - fx)
        yaw_err = _angle_wrap(desired_yaw - yaw)
        steer = _clamp(1.0 * yaw_err, -maxSteer, maxSteer)

        if dist_goal > 4.0:
            v_target = 4.0
        else:
            v_target = 2.0

        if v > v_target + 0.4:
            accel = 0.0
            brake = min(0.9, maxBrake)
        else:
            v_err = v_target - v
            if v_err > 0.1:
                accel = _clamp(0.5 * v_err / max(v_target, 0.5), 0.0, maxAccel)
                brake = 0.0
            elif v_err < -0.1:
                accel = 0.0
                brake = _clamp(0.7 * (-v_err), 0.0, maxBrake)
            else:
                accel = 0.0
                brake = 0.1

        return {"steer": steer, "accel": accel, "brake": brake, "gear": "D"}

    # ----------------------------------------------------------------------
    # micro_align 과정에서 쓰는 parking 알고리즘
    # straight in 포함

    def _compute_parking_control_with_reverse(
        self,
        t: float,
        x: float, y: float, yaw: float, v: float,
        gx: float, gy: float,
        dist_goal_rear: float,
        goal_rect: Tuple[float, float, float, float],
        maxSteer: float, maxAccel: float, maxBrake: float,
        L: float,
    ) -> Dict[str, Any]:
        """
          - micro_align: 앞뒤 움직임
          - final_forward: 전진으로 다시 접근하면서 미세 조정 - 현재 사용되고있는지 확인 필요
          - straight_in: 정렬되면 직진
        """
        cmd: Dict[str, Any] = {"steer": 0.0, "accel": 0.0, "brake": 0.0, "gear": "D"}

        fx, fy = self._rear_to_front_axle(x, y, yaw)

        dx_g = gx - x
        dy_g = gy - y
        dist_goal_real = max(math.hypot(dx_g, dy_g), 1e-6)
        attr_x = dx_g / dist_goal_real
        attr_y = dy_g / dist_goal_real

        # 앞축 주변 장애물, 벽
        base_buffer = L * 0.45
        dist_front = math.hypot(gx - fx, gy - fy)

        if dist_front < 2.0:
            safety_buffer = base_buffer * 0.6
        elif dist_front < 3.5:
            safety_buffer = base_buffer * 0.8
        else:
            safety_buffer = base_buffer

        rep_x, rep_y, eff_min_dist = self._compute_repulsion(fx, fy, safety_buffer)

        # 아주 가까운 구간(슬롯 중심까지 0.5m 이내)에서는 repulsion 끄기
        if dist_front < 0.5:
            rep_x = 0.0
            rep_y = 0.0
            eff_min_dist = 999.0

        w_attr = 3.0
        w_rep  = 0.6

        if eff_min_dist < 0.7:
            w_rep = 1.0
        if eff_min_dist < 0.4:
            w_rep = 1.4

        vec_x = w_attr * attr_x + w_rep * rep_x
        vec_y = w_attr * attr_y + w_rep * rep_y

        if abs(vec_x) < 1e-6 and abs(vec_y) < 1e-6:
            vec_x, vec_y = attr_x, attr_y

        # ───────────────── 각도/정렬 관련 값들 ─────────────────
        yaw_to_goal_fwd = math.atan2(gy - y, gx - x)
        yaw_err_fwd = _angle_wrap(yaw_to_goal_fwd - yaw)

        yaw_to_goal_rev = _angle_wrap(yaw_to_goal_fwd + math.pi)

        car_center_x = x + 0.5 * L * math.cos(yaw)
        dx_center = gx - car_center_x
        abs_dx_center = abs(dx_center)

        angle_small = math.radians(12.0)
        x_align_eps = 0.5

        # micro 앞뒤 정렬 파라미터
        MICRO_PERIOD = 3.0     # 0.3초마다 앞/뒤 전환
        MAX_MICRO_STEPS = 4     # R/D/R/D/R/D (3왕복)

        prev_phase = self.parking_phase

        # 주행 종류 (approach, align 등 조건 설정)
        if self.parking_phase == "approach":
            if abs(yaw_err_fwd) > angle_small:
                self.parking_phase = "micro_align"
                self.micro_step = 0
                self.micro_next_switch_time = t + MICRO_PERIOD

        elif self.parking_phase == "final_forward":
            if abs(yaw_err_fwd) < (angle_small * 0.6) and abs_dx_center < x_align_eps:
                self.parking_phase = "straight_in"
                self.micro_step = 0

        elif self.parking_phase == "micro_align":
            if abs(yaw_err_fwd) < math.radians(2.0) or self.micro_step >= MAX_MICRO_STEPS:
                self.parking_phase = "straight_in"
            else:
                if t >= self.micro_next_switch_time:
                    self.micro_step += 1
                    self.micro_next_switch_time = t + MICRO_PERIOD

        elif self.parking_phase == "straight_in":
            pass
        else:
            self.parking_phase = "approach"
            self.micro_step = 0

        if self.parking_phase != prev_phase:
            print(
                f"[algo] phase {prev_phase} → {self.parking_phase} "
                f"(center_dx={abs_dx_center:.2f}, dist={dist_goal_real:.2f}, "
                f"yaw_err={yaw_err_fwd*180/math.pi:.1f}deg)"
            )

        # -------------------------------------gear 설정
        if self.parking_phase in ("final_forward", "straight_in"):
            cmd["gear"] = "D"
            desired_yaw = yaw_to_goal_fwd

        elif self.parking_phase == "micro_align":
            # 짝수 step : 후진, 홀수 step : 전진
            if self.micro_step % 2 == 0:
                cmd["gear"] = "R"
                desired_yaw = yaw_to_goal_rev
            else:
                cmd["gear"] = "D"
                desired_yaw = yaw_to_goal_fwd

        else:  # approach 등 기본 상태 - D
            cmd["gear"] = "D"
            desired_yaw = math.atan2(vec_y, vec_x)

        yaw_error = _angle_wrap(desired_yaw - yaw)

        # steer (핸들)
        k_steer = 1.3
        if self.parking_phase in ("straight_in", "micro_align"):
            k_steer = 1.8

        steer_cmd = _clamp(k_steer * yaw_error, -maxSteer, maxSteer)
        cmd["steer"] = steer_cmd

        # 속도 조건, 조정은 여기서..
        if dist_goal_real > 4.0:
            v_goal = 0.9
        elif dist_goal_real > 2.0:
            v_goal = 0.6
        else:
            v_goal = 0.35

        if dist_goal_real < 1.0:
            v_goal = min(v_goal, 0.25)
        if dist_goal_real < 0.6:
            v_goal = min(v_goal, 0.15)

        if self.parking_phase == "straight_in":
            v_goal = min(v_goal, 2.0)

        if self.parking_phase == "micro_align":
            v_goal = min(v_goal, 2.0)

        if eff_min_dist < 0.7:
            v_goal = min(v_goal, 0.5)
        if eff_min_dist < 0.3:
            v_goal = min(v_goal, 0.25)

        speed = abs(v)
        desired_sign = 1 if cmd["gear"] == "D" else -1
        current_sign = 0
        if v > 1e-3:
            current_sign = 1
        elif v < -1e-3:
            current_sign = -1

        if current_sign != 0 and current_sign != desired_sign and speed > 0.15:
            cmd["accel"] = 0.0
            cmd["brake"] = min(0.7, maxBrake)
        elif speed <= 0.15:
            cmd["accel"] = min(0.2, maxAccel)
            cmd["brake"] = 0.0
        else:
            if speed < v_goal - 0.15:
                cmd["accel"] = min(0.4, maxAccel)
                cmd["brake"] = 0.0
            elif speed > v_goal + 0.15:
                cmd["accel"] = 0.0
                cmd["brake"] = min(0.5, maxBrake)
            else:
                cmd["accel"] = min(0.15, maxAccel)
                cmd["brake"] = 0.0

        return cmd


# ---------------------------------------------------------

planner = PlannerSkeleton()


def handle_map_payload(map_payload: Dict[str, Any]) -> None:
    try:
        planner.set_map(map_payload)
    except Exception as exc:
        print(f"[algo] handle_map_payload error: {exc}")


def planner_step(obs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return planner.compute_control(obs)
    except Exception as exc:
        print(f"[algo] planner_step error: {exc}")
        return {"steer": 0.0, "accel": 0.0, "brake": 0.8, "gear": "D"}