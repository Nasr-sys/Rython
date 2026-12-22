def square(x):
    return x * x

for i in range(5):
    print(square(i))
def classify(value):
    if value < 0:
        return "negative"
    else:
        if value == 0:
            return "zero"
        else:
            return "positive"

numbers = [-4, 0, 3, 7]
positive_numbers = []
total = 0

for number in numbers:
    total += number
    if number > 0:
        positive_numbers.append(number)
    print("value", number, classify(number), sep=" | ")

print("total", total, sep=" = ")
print("positive count", len(positive_numbers), sep=" = ")
print("first positive", positive_numbers[0], sep=" = ")
print("squares:")

for index in range(len(numbers)):
    print(numbers[index] * numbers[index])
