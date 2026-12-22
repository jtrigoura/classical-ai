% Eight queens: one queen per row, the list holds their columns.
% Try: queens([1,2,3,4,5,6,7,8], Qs)

select(X, [X|Xs], Xs).
select(X, [Y|Ys], [Y|Zs]) :- select(X, Ys, Zs).

queens(Columns, Qs) :- place(Columns, [], Qs).

place([], Placed, Placed).
place(Columns, Placed, Qs) :-
    select(Q, Columns, Rest),
    safe(Q, 1, Placed),
    place(Rest, [Q|Placed], Qs).

safe(_, _, []).
safe(Q, D, [P|Ps]) :-
    Up is Q + D, Down is Q - D,
    \+ P = Up, \+ P = Down,
    Next is D + 1,
    safe(Q, Next, Ps).
