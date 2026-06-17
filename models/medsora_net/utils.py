def matrix_to_list(matrix):
    return [item for row in matrix for item in row]


def flip_matrix_horizontally(data, n, m):
    matrix = [data[i * m:(i + 1) * m] for i in range(n)]
    return matrix_to_list([row[::-1] for row in matrix])


def flip_matrix_vertically(data, n, m):
    matrix = [data[i * m:(i + 1) * m] for i in range(n)]
    return matrix_to_list(matrix[::-1])


def spiral_traverse(n, m):
    result = []
    left, right, top, bottom = 0, m - 1, 0, n - 1
    while left <= right and top <= bottom:
        for i in range(left, right + 1):
            result.append((top, i))
        top += 1
        for i in range(top, bottom + 1):
            result.append((i, right))
        right -= 1
        if top <= bottom:
            for i in range(right, left - 1, -1):
                result.append((bottom, i))
            bottom -= 1
        if left <= right:
            for i in range(bottom, top - 1, -1):
                result.append((i, left))
            left += 1
    return result


def spiral_traverse_ccw(n, m):
    result = []
    left, right, top, bottom = 0, m - 1, 0, n - 1
    while left <= right and top <= bottom:
        for i in range(top, bottom + 1):
            result.append((i, left))
        left += 1
        if top <= bottom:
            for i in range(left, right + 1):
                result.append((bottom, i))
            bottom -= 1
        if left <= right:
            for i in range(bottom, top - 1, -1):
                result.append((i, right))
            right -= 1
        if top <= bottom:
            for i in range(right, left - 1, -1):
                result.append((top, i))
            top += 1
    return result


def spiral(n, m):
    result_list = []
    spiral_order = spiral_traverse(n, m)
    order_list = [0] * (n * m)
    for i, (x, y) in enumerate(spiral_order):
        order_list[x * m + y] = i

    result_list.append(order_list)
    re_order_list = [n * m - i - 1 for i in order_list]
    result_list.append(re_order_list)
    result_list.append(flip_matrix_horizontally(order_list, n, m))
    result_list.append(flip_matrix_horizontally(re_order_list, n, m))
    result_list.append(flip_matrix_vertically(order_list, n, m))
    result_list.append(flip_matrix_vertically(re_order_list, n, m))
    result_list.append(flip_matrix_vertically(flip_matrix_horizontally(order_list, n, m), n, m))
    result_list.append(flip_matrix_vertically(flip_matrix_horizontally(re_order_list, n, m), n, m))

    spiral_order_ccw = spiral_traverse_ccw(n, m)
    order_list = [0] * (n * m)
    for i, (x, y) in enumerate(spiral_order_ccw):
        order_list[x * m + y] = i

    result_list.append(order_list)
    re_order_list = [n * m - i - 1 for i in order_list]
    result_list.append(re_order_list)
    result_list.append(flip_matrix_horizontally(order_list, n, m))
    result_list.append(flip_matrix_horizontally(re_order_list, n, m))
    result_list.append(flip_matrix_vertically(order_list, n, m))
    result_list.append(flip_matrix_vertically(re_order_list, n, m))
    result_list.append(flip_matrix_vertically(flip_matrix_horizontally(order_list, n, m), n, m))
    result_list.append(flip_matrix_vertically(flip_matrix_horizontally(re_order_list, n, m), n, m))

    original_order_indexes_list = []
    for order in result_list:
        index_mapping = {index: i for i, index in enumerate(order)}
        original_order_indexes_list.append([index_mapping[i] for i in range(len(order))])
    return result_list, original_order_indexes_list

