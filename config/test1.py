
from dataclasses import dataclass, field


# @dataclass
# class User:
#     username: str="11"
#     age: int = 18
#
# user = User()
# print(user)


class User:
    def __init__(self, username: str = "111", age: int=1):
        self.username = username
        self.age = age


user = User()
print(user.username)