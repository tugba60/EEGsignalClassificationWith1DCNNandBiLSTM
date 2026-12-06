function [x1, x2, x3, x4] = decodeParams(pos)
    x1 = pos(1);
    x2 = round(pos(2));
    x3 = pos(3);
    x4 = 10 ^ pos(4); % Logaritmik uzaydan gercek learning rate degerine donus
end