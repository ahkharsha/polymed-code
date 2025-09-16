// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface IAuth {
    enum Role { NONE, PATIENT, DOCTOR, ADMIN }
    function isVerified(address _user) external view returns (bool);
    function getRole(address _user) external view returns (Role);
}