% Facts
parent(ana, bob).
parent(ana, beth).
parent(bob, carol).
parent(bob, chris).
parent(beth, dan).

% Rules
ancestor(X, Y) :- parent(X, Y).
ancestor(X, Y) :- parent(X, Z), ancestor(Z, Y).

sibling(X, Y) :- parent(P, X), parent(P, Y), X \= Y.
cousin(X, Y) :- parent(A, X), parent(B, Y), sibling(A, B).
childless(X) :- parent(_, X), \+ parent(X, _).
