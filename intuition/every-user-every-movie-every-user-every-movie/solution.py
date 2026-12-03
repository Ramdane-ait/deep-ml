def all_scores(movies, tastes):
    # movies: the catalogue (a numpy array), one row per movie: how much of each genre it has
    # tastes: everyone's tastes (a numpy array), one column per person: tastes[:, j] is how much person j likes each genre
    # return a table: one row per movie, one column per person, each cell how much that person will enjoy that movie
    ret = []
    for i in range(movies.shape[0]):
        row = []
        for j in range(tastes.shape[1]):
            s = 0
            for k in range(movies.shape[1]):
                s += movies[i][k] * tastes[k][j]
            row.append(s)
        ret.append(row)
    return ret
