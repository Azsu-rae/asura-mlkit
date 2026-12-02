

from typing import override


class MyNumber:

    def __init__(self, value):
        self.value = value
        print(f"Creating object with {value=}")

    def __add__(self, x):
        print(f"Adding {x} to {self.value}")
        self.value += x

    @override
    def __str__(self):
        return str(self.value)


num = MyNumber(5)
num+1
print(num)
