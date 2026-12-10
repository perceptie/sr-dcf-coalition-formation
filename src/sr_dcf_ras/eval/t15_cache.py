"""Build private routing tables before read-only experiments."""
from sr_dcf_ras.env.maps import get_map


if __name__ == "__main__":
    for size in (16, 32, 48, 64):
        layouts = ("rooms", "warehouse", "aisles", "multi_room") if size == 16 else ("rooms", "warehouse")
        for layout in layouts:
            world = get_map(layout, size)
            world.precompute()
            assert world.ready.all()
            print(layout, size, len(world.ready), flush=True)
