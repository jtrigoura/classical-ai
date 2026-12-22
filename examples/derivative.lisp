; Symbolic differentiation, the classic Lisp exercise.
; Expressions are numbers, symbols, (+ a b) or (* a b).

(define (cadr e) (car (cdr e)))
(define (caddr e) (car (cdr (cdr e))))

(define (make-sum a b)
  (cond ((equal? a 0) b)
        ((equal? b 0) a)
        ((and (number? a) (number? b)) (+ a b))
        (else (list '+ a b))))

(define (make-product a b)
  (cond ((or (equal? a 0) (equal? b 0)) 0)
        ((equal? a 1) b)
        ((equal? b 1) a)
        ((and (number? a) (number? b)) (* a b))
        (else (list '* a b))))

(define (derive e x)
  (cond ((number? e) 0)
        ((symbol? e) (if (equal? e x) 1 0))
        ((equal? (car e) '+)
         (make-sum (derive (cadr e) x) (derive (caddr e) x)))
        (else
         (make-sum (make-product (cadr e) (derive (caddr e) x))
                   (make-product (derive (cadr e) x) (caddr e))))))

(display (derive '(+ (* 3 (* x x)) (* 5 x)) 'x))
