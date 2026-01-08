import keyboard
import time

__all__ = ['OffsetAdjuster']

class OffsetAdjuster:
    def __init__(self, offsets=None):
        if offsets is None:
            self.offsets = [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
        else:
            self.offsets = offsets
        self.pointer = 0
        self.external_function = None
        self.run = True
        self._setup_listeners()

    def _setup_listeners(self):
        keyboard.on_press_key("up", lambda _: self._move("up", self.pointer))
        keyboard.on_press_key("down", lambda _: self._move("down", self.pointer))
        keyboard.on_press_key("left", lambda _: self._move("left", self.pointer))
        keyboard.on_press_key("right", lambda _: self._move("right", self.pointer))
        keyboard.on_press_key("enter", lambda _: self.pointer_next())
        keyboard.on_press_key("esc", lambda _: self.stop_listening())

    def change_offset(self, x_offset, y_offset, begin=0, end=0):
        self.offsets[begin:end] = [(x + x_offset, y + y_offset) for x, y in self.offsets[begin:end]]

    def _move(self, key, idx=0):
        x_offset = 0
        y_offset = 0
        if key == "up":
            x_offset = 1
        elif key == "down":
            x_offset = -1
        elif key == "left":
            y_offset = 1
        elif key == "right":
            y_offset = -1

        row = idx//3
        col = idx%3

        if idx == 0:
            self.change_offset(x_offset, y_offset, begin=0, end=1)
        else:
            self.change_offset(x_offset, y_offset, begin=col + row*3, end=3 + row*3)
        print(self._get_value())

        # 调用外部定义的函数
        if self.external_function:
            self.external_function()

    def pointer_next(self):
        self.pointer = (self.pointer + 1) % 9

    def _get_value(self):
        return self.offsets

    def stop_listening(self):
        keyboard.unhook_all()
        print("请保存配准结果：",self._get_value())
        self.run = False # 退出程序的标志

if __name__ == "__main__":
    adjuster = OffsetAdjuster()
    print("Press 'up' to increase the value, 'down' to decrease the value, 'left' to decrease the y-offset, 'right' to increase the y-offset, and 'enter' to move to the next position. Press 'esc' to exit.")
    # time.sleep(1)  # Add a delay to ensure listeners are set up
    keyboard.wait('esc')
    adjuster.stop_listening()