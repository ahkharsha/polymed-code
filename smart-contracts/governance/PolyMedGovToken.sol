// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "@openzeppelin/contracts/token/ERC20/ERC20.sol";
import "@openzeppelin/contracts/token/ERC20/extensions/ERC20Votes.sol";
import "@openzeppelin/contracts/access/Ownable.sol";
import "@openzeppelin/contracts/utils/cryptography/EIP712.sol"; // <-- ADD THIS LINE

/**
 * @title PolyMedGovToken
 * @notice An ERC20 token with voting and snapshot capabilities for DAO governance.
 * @dev Inherits from ERC20Votes which includes ERC20Permit functionality.
 */
contract PolyMedGovToken is ERC20, ERC20Votes, Ownable {
    constructor(address initialOwner)
        ERC20("PolyMed Governance", "PMV")
        // This EIP712 constructor call is required for the voting and permit functionality.
        EIP712("PolyMed Governance", "1")
        Ownable(initialOwner)
    {}

    /**
     * @notice Mints new governance tokens.
     * @dev Can only be called by the contract owner (initially the deployer, then the DAO's Timelock).
     * @param to The address to receive the new tokens.
     * @param amount The amount of tokens to mint.
     */
    function mint(address to, uint256 amount) public onlyOwner {
        _mint(to, amount);
    }

    /**
     * @dev The _update function is overridden as required by Solidity's multiple inheritance rules
     * when inheriting from both ERC20 and ERC20Votes.
     */
    function _update(address from, address to, uint256 value)
        internal
        override(ERC20, ERC20Votes)
    {
        super._update(from, to, value);
    }
}